"""Benchmark V3 Part 1: 0-Hash & 1-MiB-Hash Byte-LM Showdown + Deconfounding Ablations + 4-Bit SQNR Audit.

Directly tests Hypotheses 1 & 2 on the exact same 900 KB offline Python stdlib corpus (1x=128 -> 4x=512, 700 steps):
  - Part 1A (0-Hash, ~182K neural params):
      1. EuclideanDeltaNetV2 (3L, dense, upgraded with SwiGLU + Householder eta in (0,2))
      2. KroneckerEuclidDelta (3L, C=48, EXACT same W (x) I_3 width D=144 & chi size as CliffordSpinDelta, RMSNorm+SwiGLU)
      3. CliffordSpinDelta (Full: 3L sequential, C=48, Clifford Cl(3,0) dot+cross, Householder eta in (0,2), SO(3) Hamiltonian LLG)
      4. Ablation: CliffordSpinDelta (no-Cross: use_clifford=False)
      5. Ablation: CliffordSpinDelta (pos-eta: householder=False, eta in (0,1))
  - Part 1B (Matched 1.0 MiB Hash + Copy, ~185K neural params):
      1. EuclideanDeltaNetV2+C+H
      2. KroneckerEuclidDelta+C+H
      3. CliffordSpinDelta+C+H
  - Plus quantitative layer-by-layer 4-bit Q4_0-LS Quantization SQNR (dB) audit verifying the S^2 noise-rejection theorem.
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, load_offline_byte_corpus, set_seed
from models import CarbonBrainWrapper, count_params
from so3_v2 import eval_q4_0_ls, quantize_q4_0_ls
from so3_v3 import CliffordSpinDelta, EuclideanDeltaNetV2, KroneckerEuclideanDeltaNet


@torch.no_grad()
def measure_lyap_and_sact_v3(model, x: torch.Tensor, eps: float = 1e-3) -> tuple[float, float]:
    """Layout-aware empirical Lyapunov exponent and activation outlier ratio S_act = max|x|/rms(x)."""
    model.eval()
    _, _, flat0, state0 = model(x, return_extras=True)
    rms = flat0.pow(2).mean().sqrt().clamp_min(1e-8)
    s_act = (flat0.abs().max() / rms).item()

    if isinstance(model, CliffordSpinDelta):
        m0, _ = model.init_state(x)  # (B, T, 3, C)
        noise = torch.randn_like(m0)
        # Tangent to S^2 along dim=-2
        noise = noise - (noise * m0).sum(dim=-2, keepdim=True) * m0
        noise = noise / noise.norm(dim=-2, keepdim=True).clamp_min(1e-8) * eps
        _, _, _, state1 = model(x, return_extras=True, init_perturb=noise)
        d0 = noise.norm(dim=-2).mean().item()
        dK = (state1 - state0).norm(dim=-2).mean().item()
        n_steps = model.n_loops
    else:
        emb = model.tok_emb(x)
        noise = torch.randn_like(emb)
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8) * eps
        _, _, _, state1 = model(x, return_extras=True, init_perturb=noise)
        d0 = noise.norm(dim=-1).mean().item()
        dK = (state1 - state0).norm(dim=-1).mean().item()
        n_steps = len(getattr(model, "blocks", [1]))

    lyap = math.log(max(dK, 1e-12) / max(d0, 1e-12)) / max(n_steps, 1)
    return lyap, s_act


@torch.no_grad()
def measure_energy_v3(model, x: torch.Tensor, steps: int = 64) -> tuple[float, float, float]:
    base = getattr(model, "base", model)
    base.eval()
    m, h_ext = base.compute_anchored_field(x)
    J = base.final_core._sym_J()
    e0 = base.final_core.energy(m, h_ext, J).mean().item()
    prev, max_up = e0, 0.0
    for _ in range(steps):
        m = base.final_core.step(m, h_ext, J)
        cur = base.final_core.energy(m, h_ext, J).mean().item()
        max_up = max(max_up, cur - prev)
        prev = cur
    return e0, prev, max_up


@torch.no_grad()
def measure_q4_sqnr_db(model, x: torch.Tensor, block_size: int = 32) -> dict:
    """Measure Signal-to-Quantization-Noise Ratio (dB) on pre-head representation and logits under Q4_0-LS."""
    base = getattr(model, "base", model)
    model.eval()
    logits_fp, _, flat_fp, _ = base(x, return_extras=True)

    saved = {k: v.detach().clone() for k, v in base.state_dict().items()}
    try:
        for _, p in base.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(quantize_q4_0_ls(p.data, block_size=block_size))
        logits_qw, _, flat_qw, _ = base(x, return_extras=True)
        flat_qwa = quantize_q4_0_ls(flat_qw, block_size=block_size)
        logits_qwa = base.readout_from_flat(flat_qwa)
    finally:
        base.load_state_dict(saved)

    def sqnr(ref, noisy):
        sig = ref.pow(2).mean().clamp_min(1e-12)
        err = (ref - noisy).pow(2).mean().clamp_min(1e-12)
        return round(10.0 * math.log10((sig / err).item()), 2)

    return {
        "rep_w4_sqnr_db": sqnr(flat_fp, flat_qw),
        "rep_w4a4_sqnr_db": sqnr(flat_fp, flat_qwa),
        "logit_w4_sqnr_db": sqnr(logits_fp, logits_qw),
        "logit_w4a4_sqnr_db": sqnr(logits_fp, logits_qwa),
    }


def train_and_eval(name, ctor, eq_w, tr_data, va_data, steps=700, batch_size=24, seed=42, save_ckpt=None):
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
    drift = bpb_4x - bpb_1x
    q4_w_4x = eval_q4_0_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32, quantize_activations=False)
    q4_wa_4x = eval_q4_0_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32, quantize_activations=True)

    base_m = getattr(model, "base", model)
    probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(16)]).to(DEVICE)
    lyap, s_act = measure_lyap_and_sact_v3(base_m, probe_x)
    sqnr = measure_q4_sqnr_db(model, probe_x)

    k_curve = {}
    e_info = None
    eta_stats = None
    if isinstance(base_m, CliffordSpinDelta):
        for kv in [4, 6, 8, 16, 64]:
            k_curve[f"K={kv}"] = round(eval_bpb(model, va_data, T4, n_batches=12, n_loops=kv), 4)
        e0, e64, max_up = measure_energy_v3(model, probe_x, steps=64)
        e_info = [round(e0, 2), round(e64, 2), round(max_up, 5)]
        # Inspect learned eta distribution (are models actually using negative eigenvalues eta > 1?)
        with torch.no_grad():
            m_cur, _ = base_m.init_state(probe_x)
            etas = []
            for blk in base_m.blocks:
                mt = blk.hop._causal_spin_conv(m_cur)
                q, k, v = F.linear(mt, blk.hop.w_qkv).chunk(3, dim=-1)
                _, et = blk.hop._gates(q, k, v, m_cur, mt)
                etas.append(et)
                m_cur, _, _ = blk(m_cur, n_loops=2)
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
        "drift": round(drift, 4),
        "q4_w_4x": round(q4_w_4x, 4),
        "q4_w_delta": round(q4_w_4x - bpb_4x, 4),
        "q4_wa_4x": round(q4_wa_4x, 4),
        "q4_wa_delta": round(q4_wa_4x - bpb_4x, 4),
        "s_act": round(s_act, 2),
        "lyap": round(lyap, 3),
        "sqnr_db": sqnr,
        "e64": e_info,
        "k_curve": k_curve,
        "eta_stats": eta_stats,
    }
    print(
        f"  {name:24s} | {neural_p:6d}p (+{hash_mib:.1f}M) | 1x={bpb_1x:.3f} | 4x={bpb_4x:.3f} | "
        f"Q4(W)={q4_w_4x:.3f}({q4_w_4x-bpb_4x:+.3f}) | Q4(WA)={q4_wa_4x:.3f}({q4_wa_4x-bpb_4x:+.3f}) | "
        f"SQNR={sqnr['logit_w4a4_sqnr_db']:5.1f}dB | S={s_act:4.2f} | K={k_curve} ({elapsed:.1f}s)",
        flush=True,
    )
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    tr_data, va_data = load_offline_byte_corpus(900_000)
    V = 256

    print("\n=== PART 1A: 0-Hash Byte-LM Showdown + Kronecker Control + Ablations (~182K Params) ===")
    part1a_specs = [
        (
            "EuclidDeltaV2(3L,0H)",
            lambda: EuclideanDeltaNetV2(V, d_model=72, n_heads=6, n_layers=3, ff_mult=1.6, householder=True),
            0.0,
            None,
        ),
        (
            "KroneckerEuclid(3L,0H)",
            lambda: KroneckerEuclideanDeltaNet(V, n_groups=48, n_heads=8, n_layers=3, ff_expand=2.9, householder=True),
            0.0,
            None,
        ),
        (
            "CliffordSpinV3(Full,0H)",
            lambda: CliffordSpinDelta(
                V, n_spins=48, n_heads=8, n_layers=3, n_loops=4, ff_expand=2.0, householder=True, use_clifford=True
            ),
            0.05,
            "so3_v3_0hash_s42.pt",
        ),
        (
            "CliffordSpinV3(noCross)",
            lambda: CliffordSpinDelta(
                V, n_spins=48, n_heads=8, n_layers=3, n_loops=4, ff_expand=2.0, householder=True, use_clifford=False
            ),
            0.05,
            None,
        ),
        (
            "CliffordSpinV3(posEta)",
            lambda: CliffordSpinDelta(
                V, n_spins=48, n_heads=8, n_layers=3, n_loops=4, ff_expand=2.0, householder=False, use_clifford=True
            ),
            0.05,
            None,
        ),
    ]
    res1a = {}
    for name, ctor, eq_w, ckpt in part1a_specs:
        res1a[name] = train_and_eval(name, ctor, eq_w, tr_data, va_data, steps=700, batch_size=24, seed=42, save_ckpt=ckpt)

    print("\n=== PART 1B: Matched 1.0 MiB Hash + Copy Showdown (Untied ~185K Neural + 1.0 MiB Hash) ===")
    part1b_specs = [
        (
            "EuclidDeltaV2+C+H",
            lambda: CarbonBrainWrapper(
                EuclideanDeltaNetV2(V, d_model=72, n_heads=6, n_layers=3, ff_mult=1.6, householder=True),
                vocab_size=V, d_state=72, use_copy=True, use_hash=True, n_buckets=32768, d_hash=16,
            ),
            0.0,
        ),
        (
            "KroneckerEuclid+C+H",
            lambda: CarbonBrainWrapper(
                KroneckerEuclideanDeltaNet(V, n_groups=48, n_heads=8, n_layers=3, ff_expand=2.9, householder=True),
                vocab_size=V, d_state=144, use_copy=True, use_hash=True, n_buckets=32768, d_hash=16,
            ),
            0.0,
        ),
        (
            "CliffordSpinV3+C+H",
            lambda: CarbonBrainWrapper(
                CliffordSpinDelta(
                    V, n_spins=48, n_heads=8, n_layers=3, n_loops=4, ff_expand=2.0, householder=True, use_clifford=True
                ),
                vocab_size=V, d_state=144, use_copy=True, use_hash=True, n_buckets=32768, d_hash=16,
            ),
            0.05,
        ),
    ]
    res1b = {}
    for name, ctor, eq_w in part1b_specs:
        res1b[name] = train_and_eval(name, ctor, eq_w, tr_data, va_data, steps=700, batch_size=24, seed=42)

    out = {"part1a_0hash_ablations": res1a, "part1b_matched_hash": res1b}
    Path("results_v3_lm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v3_lm.json")


if __name__ == "__main__":
    main()
