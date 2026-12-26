"""Export trained GeoSphereDelta (k=2) checkpoints to FP32, Q4_0-LS (4-bit), and Q2_LS (2-bit) binaries for geosphere_stream_v2.

Outputs:
  - <prefix>_fp32.bin  : Exact FP32 weights (qmode=0)
  - <prefix>_q4ls.bin  : Row-aligned Sub-Block-32 Q4_0-LS 4-bit weights (qmode=1, 0.5625 B/w)
  - <prefix>_q2ls.bin  : Row-aligned Sub-Block-32 Q2_LS 2-bit symmetric {-3,-1,+1,+3} weights (qmode=2, 0.3125 B/w)
  - <prefix>_ref.bin   : 64-byte prompt + exact PyTorch FP32 reference logits
  - <prefix>_q4ref.bin : 64-byte prompt + exact PyTorch rowwise-Q4 reference logits
  - <prefix>_q2ref.bin : 64-byte prompt + exact PyTorch rowwise-Q2 reference logits
"""

import argparse
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

from export_geosphere_cpp import q4_0_ls_rowwise_quant_dequant, write_f32
from geospin import GeoSphereDelta


def q2_ls_rowwise_quant_dequant(mat: torch.Tensor, block_size: int = 32, n_iters: int = 4):
    """Return (packed_bytes, dequant_fp32_tensor) for 4-level symmetric {-3,-1,+1,+3} Q2_LS."""
    w = mat.detach().cpu().float().contiguous()
    assert w.ndim == 2
    rows, cols = w.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad > 0:
        w = F.pad(w, (0, pad))
    cols_pad = w.shape[1]
    nb_row = cols_pad // block_size
    blocks = w.view(rows * nb_row, block_size)

    s = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 3.0
    for _ in range(n_iters):
        q = (2.0 * torch.floor(blocks / (2.0 * s)) + 1.0).clamp(-3.0, 3.0)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)

    s_f16 = s.squeeze(-1).half()
    s_eff = s_f16.float().unsqueeze(-1).clamp_min(1e-8)
    q_signed = (2.0 * torch.floor(blocks / (2.0 * s_eff)) + 1.0).clamp(-3.0, 3.0)
    dequant = (q_signed * s_eff).view(rows, cols_pad)[:, :cols].contiguous()

    # Map {-3, -1, +1, +3} -> u in {0, 1, 2, 3}, pack 4 x 2-bit codes per byte matching AVX2 unpack
    u = ((q_signed + 3.0) * 0.5).round().clamp(0, 3).to(torch.int32)
    packed = (u[:, 0:8] | (u[:, 8:16] << 2) | (u[:, 16:24] << 4) | (u[:, 24:32] << 6)).to(torch.uint8)

    out = bytearray()
    out += struct.pack("<III", rows, cols, nb_row)
    s_bits = s_f16.view(torch.uint16).tolist()
    out += struct.pack(f"<{len(s_bits)}H", *s_bits)
    out += bytes(packed.reshape(-1).tolist())
    return bytes(out), dequant


def q158_ls_rowwise_quant_dequant(mat: torch.Tensor, block_size: int = 32, n_iters: int = 4):
    """Return (packed_bytes, dequant_fp32_tensor) for 1.58-bit ternary {-1,0,+1} Q1.58-LS."""
    w = mat.detach().cpu().float().contiguous()
    assert w.ndim == 2
    rows, cols = w.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad > 0:
        w = F.pad(w, (0, pad))
    cols_pad = w.shape[1]
    nb_row = cols_pad // block_size
    blocks = w.view(rows * nb_row, block_size)

    s = blocks.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    for _ in range(n_iters):
        q = (blocks / s).round().clamp(-1.0, 1.0)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)

    s_f16 = s.squeeze(-1).half()
    s_eff = s_f16.float().unsqueeze(-1).clamp_min(1e-8)
    q_signed = (blocks / s_eff).round().clamp(-1.0, 1.0)
    dequant = (q_signed * s_eff).view(rows, cols_pad)[:, :cols].contiguous()

    # Map {-1, 0, +1} -> u in {0, 1, 2}, pack 4 x 2-bit codes per byte matching AVX2 unpack
    u = (q_signed + 1.0).round().clamp(0, 2).to(torch.int32)
    packed = (u[:, 0:8] | (u[:, 8:16] << 2) | (u[:, 16:24] << 4) | (u[:, 24:32] << 6)).to(torch.uint8)

    out = bytearray()
    out += struct.pack("<III", rows, cols, nb_row)
    s_bits = s_f16.view(torch.uint16).tolist()
    out += struct.pack(f"<{len(s_bits)}H", *s_bits)
    out += bytes(packed.reshape(-1).tolist())
    return bytes(out), dequant


def export_geosphere_v2(
    ckpt_path: str,
    prefix: str,
    n_groups: int,
    k_factor: int,
    n_heads: int,
    n_layers: int,
    d_sphere: int,
    ff_expand: float,
    prompt_bytes: bytes,
    skip_fp32: bool = False,
):
    V = 256
    d_ff = int(round(n_groups * ff_expand))
    conv_k = 4
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    def make_model():
        m = GeoSphereDelta(
            vocab_size=V, n_groups=n_groups, k_factor=k_factor, n_heads=n_heads,
            d_sphere=d_sphere, n_layers=n_layers, ff_expand=ff_expand, conv_k=conv_k,
            householder=True, use_lag1=True, silu_conv=False,
        )
        m.load_state_dict(sd)
        m.eval()
        return m

    x = torch.tensor([list(prompt_bytes)], dtype=torch.long)

    def dump_mode(qmode: int):
        model = make_model()
        buf = bytearray()
        buf += struct.pack(
            "<10i", 0x47535038, qmode, V, n_groups, k_factor, n_heads, n_layers, d_sphere, d_ff, conv_k
        )

        def emit_mat(t: torch.Tensor, is_emb_or_head: bool = False):
            if qmode == 0:
                write_f32(buf, t)
                return None
            elif qmode == 1 or (qmode == 3 and is_emb_or_head):
                b, dq = q4_0_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq
            elif qmode == 2:
                b, dq = q2_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq
            else:
                b, dq = q158_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq

        dq = emit_mat(model.tok_emb.weight, is_emb_or_head=True)
        if dq is not None:
            model.tok_emb.weight.data.copy_(dq)
        dq = emit_mat(model.head.weight, is_emb_or_head=True)
        if dq is not None:
            model.head.weight.data.copy_(dq)
        write_f32(buf, model.head.bias)

        for blk in model.blocks:
            write_f32(buf, blk.conv_taps)
            for attr in ("w_qkv", "w_o", "w_lag1"):
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if dq is not None:
                    p.data.copy_(dq)
            write_f32(buf, blk.beta_head.weight)
            write_f32(buf, blk.beta_head.bias)
            write_f32(buf, blk.eta_head.weight)
            write_f32(buf, blk.eta_head.bias)
            write_f32(buf, F.softplus(blk.raw_eta_hop))
            for attr in ("w_gv", "w_ff_o"):
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if dq is not None:
                    p.data.copy_(dq)
            write_f32(buf, blk.ff_bias)
            write_f32(buf, F.softplus(blk.raw_eta_ffn))

        with torch.no_grad():
            logits, _ = model(x)
        return bytes(buf), logits

    def save_ref(path: str, logits: torch.Tensor):
        ref = bytearray()
        ref += struct.pack("<i", len(prompt_bytes))
        ref += prompt_bytes
        write_f32(ref, logits[0])
        Path(path).write_bytes(bytes(ref))

    if not skip_fp32:
        fp32_b, lg_fp = dump_mode(0)
        Path(f"{prefix}_fp32.bin").write_bytes(fp32_b)
        save_ref(f"{prefix}_ref.bin", lg_fp)
    else:
        fp32_b, lg_fp = None, None

    q4_b, lg_q4 = dump_mode(1)
    Path(f"{prefix}_q4ls.bin").write_bytes(q4_b)
    save_ref(f"{prefix}_q4ref.bin", lg_q4)

    q2_b, lg_q2 = dump_mode(2)
    Path(f"{prefix}_q2ls.bin").write_bytes(q2_b)
    save_ref(f"{prefix}_q2ref.bin", lg_q2)

    q158_b, lg_q158 = dump_mode(3)
    Path(f"{prefix}_q158ls.bin").write_bytes(q158_b)
    save_ref(f"{prefix}_q158ref.bin", lg_q158)

    print(
        f"Exported {prefix}: Q4={len(q4_b)/1048576:.2f} MiB | Q2={len(q2_b)/1048576:.2f} MiB | Q1.58={len(q158_b)/1048576:.2f} MiB"
        + (f" | FP32={len(fp32_b)/1048576:.2f} MiB" if fp32_b else "")
    )


def export_truedense_v2(
    ckpt_path: str,
    prefix: str,
    n_groups: int,
    n_heads: int,
    n_layers: int,
    ff_expand: float,
    prompt_bytes: bytes,
    skip_fp32: bool = False,
    d_ff: int | None = None,
    export_q158: bool = True,
):
    """Export CleanKroneckerDeltaNet / HadamardTrueDenseLM (k=1, RMSNorm, magic 'TDK1' = 0x314B4454)."""
    from bench_v7_audit import CleanKroneckerDeltaNet

    V = 256
    k_factor = 1
    d_ff_eff = int(round(n_groups * ff_expand)) if d_ff is None else int(d_ff)
    conv_k = 4
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    def make_model():
        if d_ff is not None and (n_groups % 32 == 0) and (d_ff_eff % 32 == 0):
            from hadamard_quant import HadamardTrueDenseLM
            m = HadamardTrueDenseLM(
                vocab_size=V, d_model=n_groups, n_heads=n_heads, n_layers=n_layers,
                d_ff=d_ff_eff, chunk_size=32, conv_k=conv_k, use_hadamard=False, enable_qat=False,
            )
        else:
            m = CleanKroneckerDeltaNet(
                vocab_size=V, n_groups=n_groups, k_factor=k_factor, n_heads=n_heads,
                n_layers=n_layers, ff_expand=ff_expand, use_lag1=True, silu_conv=False, chunk_size=32,
            )
        m.load_state_dict(sd)
        m.eval()
        return m

    x = torch.tensor([list(prompt_bytes)], dtype=torch.long)

    def dump_mode(qmode: int):
        model = make_model()
        buf = bytearray()
        # Magic 'TDK1' = 0x314B4454, d_sphere=1 placeholder
        buf += struct.pack(
            "<10i", 0x314B4454, qmode, V, n_groups, 1, n_heads, n_layers, 1, d_ff_eff, conv_k
        )

        def emit_mat(t: torch.Tensor, is_emb_or_head: bool = False):
            if qmode == 0:
                write_f32(buf, t)
                return None
            elif qmode == 1 or (qmode == 3 and is_emb_or_head):
                b, dq = q4_0_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq
            elif qmode == 2:
                b, dq = q2_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq
            else:
                b, dq = q158_ls_rowwise_quant_dequant(t)
                buf.extend(b)
                return dq

        dq = emit_mat(model.tok_emb.weight, is_emb_or_head=True)
        if dq is not None:
            model.tok_emb.weight.data.copy_(dq)
        write_f32(buf, model.norm.w)
        dq = emit_mat(model.head.weight, is_emb_or_head=True)
        if dq is not None:
            model.head.weight.data.copy_(dq)
        write_f32(buf, model.head.bias)

        for blk in model.blocks:
            write_f32(buf, blk.n1.w)
            write_f32(buf, blk.conv_taps)
            for attr in ("w_qkv", "w_o", "w_lag1"):
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if dq is not None:
                    p.data.copy_(dq)
            write_f32(buf, blk.beta_head.weight)
            write_f32(buf, blk.beta_head.bias)
            write_f32(buf, blk.eta_head.weight)
            write_f32(buf, blk.eta_head.bias)
            write_f32(buf, blk.n2.w)
            for attr in ("w_gv", "w_ff_o"):
                p = getattr(blk, attr)
                dq = emit_mat(p)
                if dq is not None:
                    p.data.copy_(dq)
            write_f32(buf, blk.ff_bias)

        with torch.no_grad():
            logits, _ = model(x)
        return bytes(buf), logits

    def save_ref(path: str, logits: torch.Tensor):
        ref = bytearray()
        ref += struct.pack("<i", len(prompt_bytes))
        ref += prompt_bytes
        write_f32(ref, logits[0])
        Path(path).write_bytes(bytes(ref))

    if not skip_fp32:
        fp32_b, lg_fp = dump_mode(0)
        Path(f"{prefix}_fp32.bin").write_bytes(fp32_b)
        save_ref(f"{prefix}_ref.bin", lg_fp)
    else:
        fp32_b = None

    q4_b, lg_q4 = dump_mode(1)
    Path(f"{prefix}_q4ls.bin").write_bytes(q4_b)
    save_ref(f"{prefix}_q4ref.bin", lg_q4)

    q2_b, lg_q2 = dump_mode(2)
    Path(f"{prefix}_q2ls.bin").write_bytes(q2_b)
    save_ref(f"{prefix}_q2ref.bin", lg_q2)

    q158_msg = ""
    if export_q158:
        q158_b, lg_q158 = dump_mode(3)
        Path(f"{prefix}_q158ls.bin").write_bytes(q158_b)
        save_ref(f"{prefix}_q158ref.bin", lg_q158)
        q158_msg = f" | Q1.58={len(q158_b)/1048576:.2f} MiB"

    print(
        f"Exported TDK1 {prefix}: Q4={len(q4_b)/1048576:.2f} MiB | Q2={len(q2_b)/1048576:.2f} MiB{q158_msg}"
        + (f" | FP32={len(fp32_b)/1048576:.2f} MiB" if fp32_b else "")
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("gsp8", "tdk1"), default="gsp8")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n-groups", type=int, required=True)
    ap.add_argument("--k-factor", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--d-sphere", type=int, default=22)
    ap.add_argument("--ff-expand", type=float, required=True)
    ap.add_argument("--skip-fp32", action="store_true")
    ap.add_argument("--prompt", default="Once upon a time, a little girl named Lily went to the park with ")
    args = ap.parse_args()
    prompt_b = args.prompt.encode("utf-8")[:64]
    if args.arch == "tdk1":
        export_truedense_v2(
            args.ckpt, args.prefix, args.n_groups, args.n_heads, args.n_layers,
            args.ff_expand, prompt_b, skip_fp32=args.skip_fp32,
        )
    else:
        export_geosphere_v2(
            args.ckpt, args.prefix, args.n_groups, args.k_factor, args.n_heads, args.n_layers,
            args.d_sphere, args.ff_expand, prompt_b, skip_fp32=args.skip_fp32,
        )
