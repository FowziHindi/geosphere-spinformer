"""Export trained GeoSphereDelta (k=2) weights to FP32 and Row-Aligned Split-Half Q4_0-LS 4-Bit binaries.

Exports:
  - <prefix>_fp32.bin   : Exact FP32 weights
  - <prefix>_q4ls.bin   : Row-aligned split-half Sub-Block-32 Q4_0-LS 4-bit weights (aligned to stored fp16 scale!)
  - <prefix>_ref.bin    : 64-byte prompt + exact PyTorch FP32 reference logits
  - <prefix>_q4ref.bin  : 64-byte prompt + exact PyTorch rowwise-Q4 reference logits (for <1e-4 bit-parity test)
"""

import argparse
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

from geospin import GeoSphereDelta


def q4_0_ls_rowwise_quant_dequant(mat: torch.Tensor, block_size: int = 32, n_iters: int = 3):
    """Return (packed_bytes, dequant_fp32_tensor) using identical stored fp16 scales."""
    w = mat.detach().cpu().float().contiguous()
    assert w.ndim == 2
    rows, cols = w.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad > 0:
        w = F.pad(w, (0, pad))
    cols_pad = w.shape[1]
    nb_row = cols_pad // block_size
    blocks = w.view(rows * nb_row, block_size)

    s = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    for _ in range(n_iters):
        q = (blocks / s).round().clamp(-7.0, 7.0)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)

    s_f16 = s.squeeze(-1).half()
    s_eff = s_f16.float().unsqueeze(-1).clamp_min(1e-8)
    q_signed = (blocks / s_eff).round().clamp(-7.0, 7.0)
    dequant = (q_signed * s_eff).view(rows, cols_pad)[:, :cols].contiguous()

    q_u4 = q_signed.to(torch.int32) + 8  # [1..15]
    out = bytearray()
    out += struct.pack("<III", rows, cols, nb_row)
    s_bits = s_f16.view(torch.uint16).tolist()
    out += struct.pack(f"<{len(s_bits)}H", *s_bits)
    q_lo = q_u4[:, :16]
    q_hi = q_u4[:, 16:]
    packed = ((q_hi << 4) | q_lo).to(torch.uint8).reshape(-1).tolist()
    out += bytes(packed)
    return bytes(out), dequant


def write_f32(buf: bytearray, t: torch.Tensor):
    vals = t.detach().cpu().float().contiguous().reshape(-1).tolist()
    buf += struct.pack(f"<{len(vals)}f", *vals)


def export_geosphere(
    ckpt_path: str,
    prefix: str,
    n_groups: int,
    k_factor: int,
    n_heads: int,
    n_layers: int,
    d_sphere: int,
    ff_expand: float,
    prompt_bytes: bytes,
):
    V = 256
    d_ff = int(round(n_groups * ff_expand))
    conv_k = 4
    model = GeoSphereDelta(
        vocab_size=V,
        n_groups=n_groups,
        k_factor=k_factor,
        n_heads=n_heads,
        d_sphere=d_sphere,
        n_layers=n_layers,
        ff_expand=ff_expand,
        conv_k=conv_k,
        householder=True,
        use_lag1=True,
        silu_conv=False,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    # Dump FP32 reference logits first
    x = torch.tensor([list(prompt_bytes)], dtype=torch.long)
    with torch.no_grad():
        logits_fp, _ = model(x)

    def dump(quantized: bool) -> bytes:
        buf = bytearray()
        # Magic 'GSP8' = 0x47535038 + flags + dims (10 int32s)
        buf += struct.pack(
            "<10i",
            0x47535038,
            1 if quantized else 0,
            V,
            n_groups,
            k_factor,
            n_heads,
            n_layers,
            d_sphere,
            d_ff,
            conv_k,
        )

        def emit_mat(t: torch.Tensor):
            if quantized:
                b, dq = q4_0_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq
            else:
                write_f32(buf, t)
                return None

        # Global embedding + readout head
        dq = emit_mat(model.tok_emb.weight)
        if quantized:
            model.tok_emb.weight.data.copy_(dq)
        dq = emit_mat(model.head.weight)
        if quantized:
            model.head.weight.data.copy_(dq)
        write_f32(buf, model.head.bias)

        for blk in model.blocks:
            write_f32(buf, blk.conv_taps)  # [conv_k-1, k, C]
            for attr in ["w_qkv", "w_o", "w_lag1"]:
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if quantized:
                    p.data.copy_(dq)
            write_f32(buf, blk.beta_head.weight)  # [H, D]
            write_f32(buf, blk.beta_head.bias)    # [H]
            write_f32(buf, blk.eta_head.weight)   # [H, D]
            write_f32(buf, blk.eta_head.bias)     # [H]
            write_f32(buf, F.softplus(blk.raw_eta_hop))  # [n_spheres]

            for attr in ["w_gv", "w_ff_o"]:
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if quantized:
                    p.data.copy_(dq)
            write_f32(buf, blk.ff_bias)                  # [k, d_ff]
            write_f32(buf, F.softplus(blk.raw_eta_ffn))  # [n_spheres]
        return bytes(buf)

    fp32_b = dump(quantized=False)
    q4_b = dump(quantized=True)  # also updates model weights in-place to exact dequantized Q4_0-LS!
    with torch.no_grad():
        logits_q4, _ = model(x)

    Path(f"{prefix}_fp32.bin").write_bytes(fp32_b)
    Path(f"{prefix}_q4ls.bin").write_bytes(q4_b)

    def save_ref(path: str, logits: torch.Tensor):
        ref = bytearray()
        ref += struct.pack("<i", len(prompt_bytes))
        ref += prompt_bytes
        write_f32(ref, logits[0])
        Path(path).write_bytes(bytes(ref))

    save_ref(f"{prefix}_ref.bin", logits_fp)
    save_ref(f"{prefix}_q4ref.bin", logits_q4)

    max_q_diff = (logits_fp - logits_q4).abs().max().item()
    print(
        f"Exported {prefix}_fp32.bin ({len(fp32_b)/1024:.1f} KiB) & "
        f"{prefix}_q4ls.bin ({len(q4_b)/1024:.1f} KiB — {len(fp32_b)/len(q4_b):.2f}x smaller!) "
        f"| q4_vs_fp32_max_diff={max_q_diff:.3f} | refs saved"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n-groups", type=int, required=True)
    ap.add_argument("--k-factor", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--d-sphere", type=int, required=True)
    ap.add_argument("--ff-expand", type=float, required=True)
    ap.add_argument("--prompt", default="Once upon a time, a little girl named Lily went to the park with ")
    args = ap.parse_args()
    export_geosphere(
        args.ckpt,
        args.prefix,
        args.n_groups,
        args.k_factor,
        args.n_heads,
        args.n_layers,
        args.d_sphere,
        args.ff_expand,
        args.prompt.encode("utf-8")[:64],
    )
