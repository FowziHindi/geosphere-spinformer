"""Benchmark V4: SU2SpinorV4 (Exact Right-SU(2)-Equivariant Quaternion Spinor Architecture on (S^3)^C).

Head-to-head apples-to-apples comparison on the exact same 900 KB offline Byte-LM benchmark
(1x=128 -> 4x=512, 700 steps, ~180K neural params) against results_v3_lm.json:
  - SU2SpinorV4(0H):   4L, C=40 spinors (D=160), H=8, Dh=20, ff=2.2 (179.6K params)
  - SU2SpinorV4+C+H:   same + 1.0 MiB Hash + Copy Radar
Also tests extreme sub-4-bit quantization (Q3_0-LS, per-tensor W4A4) against EuclidDeltaV2 and KroneckerEuclid.
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, load_offline_byte_corpus, set_seed
from bench_v3_lm import measure_q4_sqnr_db
from models import CarbonBrainWrapper, count_params
from so3_v2 import eval_q4_0_ls
from su2_spinor import SU2SpinorDelta


@torch.no_grad()
def measure_su2_lyap_sact_energy(model, x: torch.Tensor, eps: float = 1e-3):
    base = getattr(model, "base", model)
    base.eval()
    _, _, flat0, state0 = base(x, return_extras=True)
    rms = flat0.pow(2).mean().sqrt().clamp_min(1e-8)
    s_act = (flat0.abs().max() / rms).item()

    q0, _ = base.init_state(x)  # (B, T, 4, C)
    noise = torch.randn_like(q0)
    noise = noise - (noise * q0).sum(dim=-2, keepdim=True) * q0
    noise = noise / noise.norm(dim=-2, keepdim=True).clamp_min(1e-8) * eps
    _, _, _, state1 = base(x, return_extras=True, init_perturb=noise)
    d0 = noise.norm(dim=-2).mean().item()
    dK = (state1 - state0).norm(dim=-2).mean().item()
    lyap = math.log(max(dK, 1e-12) / max(d0, 1e-12)) / max(base.n_loops, 1)

    qs, h_ext = base.compute_anchored_field(x)
    J = base.final_core._sym_J()
    e0 = base.final_core.energy(qs, h_ext, J).mean().item()
    prev, max_up = e0, 0.0
    for _ in range(64):
        qs = base.final_core.step(qs, h_ext, J)
        cur = base.final_core.energy(qs, h_ext, J).mean().item()
        max_up = max(max_up, cur - prev)
        prev = cur
    return lyap, s_act, [round(e0, 2), round(prev, 2), round(max_up, 5)]


def quantize_nbits_ls(t: torch.Tensor, bits: int = 3, block_size: int = 32, n_iters: int = 3) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)  # 3 for 3-bit, 1 for 2-bit
    orig_shape = t.shape
    flat = t.reshape(-1)
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    s = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    for _ in range(n_iters):
        q = (blocks / s).round().clamp(-qmax, qmax)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)
    q = (blocks / s).round().clamp(-qmax, qmax)
    return (q * s.half().float()).view(-1)[:n].view(orig_shape)


@torch.no_grad()
def eval_q3_ls(model, eval_fn, block_size: int = 32):
    base = getattr(model, "base", model)
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(quantize_nbits_ls(p.data, bits=3, block_size=block_size))
        orig_ro = base.readout_from_flat
        base.readout_from_flat = lambda flat: orig_ro(quantize_nbits_ls(flat, bits=3, block_size=block_size))
        try:
            res = eval_fn(model)
        finally:
            base.readout_from_flat = orig_ro
    finally:
        model.load_state_dict(saved)
    return res


def run_one(name, ctor, eq_w, tr_data, va_data, steps=700, batch_size=24, seed=42, save_ckpt=None):
    T1, T4, V = 128, 512, 256
    set_seed(seed)
    model = ctor().to(DEVICE)
    total_p = count_params(model)
    hash_p = count_params(model.hash_mem.table) if getattr(model, "hash_mem", None) is not None else 0
    neural_p = total_p - hash_p
    hash_mib = (hash_p * 2) / (1024 * 1024)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.time()
    model.train()
    max_start = len(tr_data) - T1 - 1
    for step in range(steps):
        starts = torch.randint(0, max_start, (batch_size,))
        xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
        yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
        logits, eq_loss = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1)) + eq_w * eq_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 350 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    elapsed = time.time() - t0

    bpb_1x = eval_bpb(model, va_data, T1)
    bpb_4x = eval_bpb(model, va_data, T4)
    q4_w = eval_q4_0_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32, quantize_activations=False)
    q4_wa = eval_q4_0_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32, quantize_activations=True)
    q3_wa = eval_q3_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32)

    base_m = getattr(model, "base", model)
    probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(16)]).to(DEVICE)
    lyap, s_act, e64 = measure_su2_lyap_sact_energy(model, probe_x)
    sqnr = measure_q4_sqnr_db(model, probe_x)

    k_curve = {}
    for kv in [4, 6, 8, 16, 64]:
        k_curve[f"K={kv}"] = round(eval_bpb(model, va_data, T4, n_batches=12, n_loops=kv), 4)

    with torch.no_grad():
        q_cur, _ = base_m.init_state(probe_x)
        etas = []
        for blk in base_m.blocks:
            qt = blk.hop._causal_conv(q_cur)
            Q, K, _ = F.linear(qt, blk.hop.w_qkv).chunk(3, dim=-1)
            _, et = blk.hop._gates(Q, K, q_cur, qt)
            etas.append(et)
            q_cur, _, _ = blk(q_cur, n_loops=1)
        all_et = torch.cat(etas, dim=-1)
        eta_stats = {
            "mean": round(all_et.mean().item(), 3),
            "max": round(all_et.max().item(), 3),
            "frac_gt_1": round((all_et > 1.0).float().mean().item(), 3),
        }

    if save_ckpt is not None:
        torch.save(base_m.state_dict(), save_ckpt)

    row = {
        "neural_params": neural_p,
        "hash_mib": round(hash_mib, 2),
        "sec": round(elapsed, 1),
        "bpb_1x": round(bpb_1x, 4),
        "bpb_4x": round(bpb_4x, 4),
        "drift": round(bpb_4x - bpb_1x, 4),
        "q4_w_4x": round(q4_w, 4),
        "q4_w_delta": round(q4_w - bpb_4x, 4),
        "q4_wa_4x": round(q4_wa, 4),
        "q4_wa_delta": round(q4_wa - bpb_4x, 4),
        "q3_wa_4x": round(q3_wa, 4),
        "q3_wa_delta": round(q3_wa - bpb_4x, 4),
        "s_act": round(s_act, 2),
        "lyap": round(lyap, 3),
        "sqnr_db": sqnr,
        "e64": e64,
        "k_curve": k_curve,
        "eta_stats": eta_stats,
    }
    print(
        f"  {name:22s} | {neural_p:6d}p (+{hash_mib:.1f}M) | 1x={bpb_1x:.3f} | 4x={bpb_4x:.3f} | "
        f"Q4(WA)={q4_wa:.3f}({q4_wa-bpb_4x:+.3f}) | Q3(WA)={q3_wa:.3f}({q3_wa-bpb_4x:+.3f}) | "
        f"SQNR={sqnr['logit_w4a4_sqnr_db']:5.1f}dB | S={s_act:4.2f} | E64={e64} | K={k_curve} ({elapsed:.1f}s)",
        flush=True,
    )
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    tr_data, va_data = load_offline_byte_corpus(900_000)
    V = 256
    out = {}
    out["SU2SpinorV4(0H)"] = run_one(
        "SU2SpinorV4(0H)",
        lambda: SU2SpinorDelta(V, n_spinors=40, n_heads=8, n_layers=4, n_loops=4, ff_expand=2.2, householder=True),
        0.04,
        tr_data,
        va_data,
        save_ckpt="su2_v4_0hash_s42.pt",
    )
    out["SU2SpinorV4+C+H"] = run_one(
        "SU2SpinorV4+C+H",
        lambda: CarbonBrainWrapper(
            SU2SpinorDelta(V, n_spinors=40, n_heads=8, n_layers=4, n_loops=4, ff_expand=2.2, householder=True),
            vocab_size=V, d_state=160, use_copy=True, use_hash=True, n_buckets=32768, d_hash=16,
        ),
        0.04,
        tr_data,
        va_data,
    )
    Path("results_v4_su2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v4_su2.json")


if __name__ == "__main__":
    main()
