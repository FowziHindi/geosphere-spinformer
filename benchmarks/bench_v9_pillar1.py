"""Phase 3 Pillar 1: Dual-Manifold Geometry (GeoSphere x Muon) & 8.3M Confound Audit.

Tests all Pillar 1 hypotheses and kill-gates cleanly on TinyStoriesV2:
  - Part 1A (8.3M LR-Sweep Confound Audit, 1,200 steps, eff_batch=16, T=256, hybrid bf16 WY):
      Sweeps lr in [1.5e-3, 3.0e-3, 5.0e-3] across matched ~8.3M models:
        1. StandardGPT-SwiGLU-8.3M (RMSNorm + RoPE + FlashAttention + SwiGLU)
        2. TrueDense-k1-8.2M       (RMSNorm + Householder DeltaNet, k=1)
        3. Kronecker-k2-8.3M       (RMSNorm + W (x) I_2 Householder DeltaNet, k=2)
        4. GeoSphere-k2-8.3M(S^21) (0-Norm, 0-RoPE unit-RMS hyperspheres)
      Kill-gate 1A: retract the 8.3M GeoSphere advantage claim if LR-tuned RMSNorm or StandardGPT wins.
  - Part 1B (Deep-Thin 12L & 18L Zero-Norm Stability, ~2.5-2.7M params, 800 steps):
      Compares GeoSphere-k2 (0-Norm) vs Kronecker-k2 (RMSNorm) vs Kronecker-k2 (NoNorm) at 12L and 18L.
  - Part 1C (Dual-Manifold Muon x GeoSphere vs Muon x Kronecker vs Best AdamW at ~8.3M + Q3/Q2/Q1.58 floor):
      Calibrates lr_muon on a fast 2.6M probe, then runs full 1,200-step 8.3M comparison.
      Kill-gate 1B: reject Dual-Manifold if it fails to beat best-LR AdamW GeoSphere or cut Q2_LS degradation.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v4_su2 import quantize_nbits_ls
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split, measure_sqnr_safe
from geospin import GeoSphereDelta
from models import RMSNorm, apply_rope, count_params
from muon_opt import (
    MuonAdamW,
    measure_weight_outlier_ratio,
    quantize_q2_symmetric_ls,
    quantize_ternary_ls,
)
from so3_v2 import quantize_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class SwiGLUTransformerBlock(nn.Module):
    """Modern LLaMA-style Transformer block: Pre-RMSNorm + RoPE + FlashAttention + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        assert d_model % (2 * n_heads) == 0, "d_model must be divisible by 2*n_heads for RoPE"
        self.n_heads = n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w_gv = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_ff_o = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        dh = D // self.n_heads
        q = q.view(B, T, self.n_heads, dh).transpose(1, 2)
        k = k.view(B, T, self.n_heads, dh).transpose(1, 2)
        v = v.view(B, T, self.n_heads, dh).transpose(1, 2)
        q, k = apply_rope(q, k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, D))
        g, val = self.w_gv(self.n2(x)).chunk(2, dim=-1)
        return x + self.w_ff_o(F.silu(g) * val)


class StandardGPTSwiGLU(nn.Module):
    """Matched modern Transformer control (RMSNorm + RoPE + FlashAttention + SwiGLU)."""

    def __init__(self, vocab_size: int, d_model: int = 384, n_heads: int = 8, n_layers: int = 6, d_ff: int = 672):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([SwiGLUTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, out, h) if return_extras else (logits, zero)


def make_nonorm_kronecker(vocab_size: int, n_groups: int, k_factor: int, n_heads: int, n_layers: int, ff_expand: float, chunk_size: int = 64):
    """Exact CleanKroneckerDeltaNet with all RMSNorm layers stripped (negative control for deep zero-Norm)."""
    m = CleanKroneckerDeltaNet(vocab_size, n_groups, k_factor, n_heads, n_layers=n_layers, ff_expand=ff_expand, chunk_size=chunk_size)
    for blk in m.blocks:
        blk.n1 = nn.Identity()
        blk.n2 = nn.Identity()
    m.norm = nn.Identity()
    return m


@torch.no_grad()
def eval_quant_fn(model: nn.Module, eval_fn, qfn):
    """Evaluate W+A quantization safely on any model (weights >= 2D + readout activations)."""
    base = getattr(model, "base", model)
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(qfn(p.data))
        orig = base.readout_from_flat
        base.readout_from_flat = lambda flat: orig(qfn(flat))
        try:
            return eval_fn(model)
        finally:
            base.readout_from_flat = orig
    finally:
        model.load_state_dict(saved)


@torch.no_grad()
def evaluate_full(model: nn.Module, va_data: torch.Tensor, T1: int = 256, T4: int = 1024, T8: int = 2048) -> dict:
    """Evaluate 1x/4x/8x bpb + Q4/Q3/Q2/Q1.58 LS + SQNR + S_act + S_w in clean FP32."""
    model.eval()
    b1 = eval_bpb(model, va_data, T1, n_batches=20, batch_size=8)
    b4 = eval_bpb(model, va_data, T4, n_batches=12, batch_size=4)
    b8 = eval_bpb(model, va_data, T8, n_batches=8, batch_size=2)

    ev4 = lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=4)
    q4 = eval_quant_fn(model, ev4, lambda t: quantize_q4_0_ls(t, block_size=32))
    q3 = eval_quant_fn(model, ev4, lambda t: quantize_nbits_ls(t, bits=3, block_size=32))
    q2 = eval_quant_fn(model, ev4, lambda t: quantize_q2_symmetric_ls(t, block_size=32))
    q158 = eval_quant_fn(model, ev4, lambda t: quantize_ternary_ls(t, block_size=32))

    probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(4)]).to(DEVICE)
    sqnr = measure_sqnr_safe(model, probe_x)
    _, _, flat0, _ = model(probe_x, return_extras=True)
    s_act = (flat0.float().abs().max() / flat0.float().pow(2).mean().sqrt().clamp_min(1e-8)).item()
    s_w = measure_weight_outlier_ratio(model)
    del probe_x, flat0
    return {
        "bpb_1x_256": round(b1, 4),
        "bpb_4x_1024": round(b4, 4),
        "bpb_8x_2048": round(b8, 4),
        "drift_1x_8x": round(b8 - b1, 4),
        "q4_4x": round(q4, 4),
        "q4_delta": round(q4 - b4, 4),
        "q3_4x": round(q3, 4),
        "q3_delta": round(q3 - b4, 4),
        "q2_4x": round(q2, 4),
        "q2_delta": round(q2 - b4, 4),
        "q158_4x": round(q158, 4),
        "q158_delta": round(q158 - b4, 4),
        "sqnr_db": sqnr,
        "s_act": round(s_act, 2),
        "s_w": s_w,
    }


def train_model_bf16(
    name: str,
    ctor,
    tr_data: torch.Tensor,
    va_data: torch.Tensor,
    steps: int = 1200,
    batch_size: int = 16,
    T1: int = 256,
    lr: float = 1.5e-3,
    optimizer_type: str = "adamw",
    lr_muon: float = 0.02,
    seed: int = 42,
    save_ckpt: str | None = None,
) -> dict:
    """Train with hybrid bf16 WY autocast, tracking NaNs, peak grad norm, and wall-clock time."""
    V = 256
    set_seed(seed)
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    if optimizer_type == "muon":
        opt = MuonAdamW(model, lr_muon=lr_muon, lr_adamw=lr, weight_decay=1e-2)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    max_start = len(tr_data) - T1 - 1
    t0 = time.time()
    model.train()
    diverged = False
    max_gnorm = 0.0
    last_loss = float("nan")
    for step in range(steps):
        starts = torch.randint(0, max_start, (batch_size,))
        xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
        yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(xb)
            loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))
        if not torch.isfinite(loss):
            diverged = True
            print(f"    [{name}] DIVERGED (NaN/Inf loss) at step {step+1}/{steps}!", flush=True)
            break
        last_loss = loss.item()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        if math.isfinite(gn):
            max_gnorm = max(max_gnorm, gn)
        else:
            diverged = True
            print(f"    [{name}] DIVERGED (NaN/Inf grad) at step {step+1}/{steps}!", flush=True)
            break
        opt.step()
        sched.step()
        if (step + 1) % max(steps // 3, 1) == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={last_loss:.4f} gnorm={gn:.2f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0

    if diverged:
        row = {"params": n_params, "lr": lr, "opt": optimizer_type, "lr_muon": lr_muon if optimizer_type == "muon" else None,
               "sec": round(el, 1), "diverged": True, "max_gnorm": round(max_gnorm, 2)}
    else:
        metrics = evaluate_full(model, va_data, T1=T1)
        if save_ckpt is not None:
            torch.save(model.state_dict(), save_ckpt)
        row = {
            "params": n_params, "lr": lr, "opt": optimizer_type,
            "lr_muon": lr_muon if optimizer_type == "muon" else None,
            "sec": round(el, 1), "diverged": False, "max_gnorm": round(max_gnorm, 2),
            **metrics,
        }
        print(
            f"  {name:34s} | {n_params/1e6:5.3f}M | 1x={row['bpb_1x_256']:.4f} | 4x={row['bpb_4x_1024']:.4f} | "
            f"8x={row['bpb_8x_2048']:.4f} | Q4={row['q4_4x']:.4f}({row['q4_delta']:+.4f}) | "
            f"Q3={row['q3_4x']:.4f} | Q2={row['q2_4x']:.4f}({row['q2_delta']:+.4f}) | "
            f"Q1.58={row['q158_4x']:.4f}({row['q158_delta']:+.4f}) | S={row['s_act']:.2f} Sw={row['s_w']:.2f} ({el:.1f}s)",
            flush=True,
        )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def self_check():
    """Verify matched param counts, strict causality (<1e-5), and finite bf16 backward on all Pillar 1 models."""
    V = 256
    specs = [
        ("StandardGPT-SwiGLU-8.3M", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672), (8_000_000, 8_600_000)),
        ("TrueDense-k1-8.2M",       lambda: CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64), (8_000_000, 8_600_000)),
        ("Kronecker-k2-8.3M",       lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85, chunk_size=64), (8_000_000, 8_600_000)),
        ("GeoSphere-k2-8.3M(S^21)", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64), (8_000_000, 8_600_000)),
        ("GeoSphere-k2-12L",        lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=12, ff_expand=1.60, chunk_size=64), (2_400_000, 2_800_000)),
        ("GeoSphere-k2-18L",        lambda: GeoSphereDelta(V, 112, 2, 8, d_sphere=16, n_layers=18, ff_expand=1.75, chunk_size=64), (2_300_000, 2_700_000)),
    ]
    x = torch.randint(0, V, (1, 48), device=DEVICE)
    x2 = x.clone()
    x2[:, 24:] = (x2[:, 24:] + 1) % V
    for name, ctor, (lo, hi) in specs:
        set_seed(0)
        m = ctor().to(DEVICE)
        np = count_params(m)
        assert lo <= np <= hi, f"{name} params={np} outside [{lo}, {hi}]"
        m.eval()
        with torch.no_grad():
            l1, _ = m(x)
            l2, _ = m(x2)
            cdiff = (l1[:, :24] - l2[:, :24]).abs().max().item()
            assert cdiff < 1e-5, f"{name} causality leak: {cdiff}"
        m.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(x)
            lg.pow(2).mean().backward()
        for pn, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name}.{pn} bad grad"
        print(f"  OK {name:26s} | {np/1e6:.3f}M | causal={cdiff:.1e}", flush=True)
        del m
        torch.cuda.empty_cache()
    print("bench_v9_pillar1.self_check PASSED", flush=True)


def load_or_init_results(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"part1a_lr_audit_8m": {}, "part1b_deep_thin": {}, "part1c_dual_manifold": {}}


def save_results(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["check", "1a", "1b", "1c", "1d", "all"], default="all")
    args = ap.parse_args()

    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    self_check()
    if args.part == "check":
        return

    out_path = Path("results_v9_pillar1.json")
    data = load_or_init_results(out_path)
    tr_data, va_data, meta = load_tinystories_split()
    data["corpus"] = meta
    V = 256

    if args.part in ("1a", "all"):
        print("\n=== PILLAR 1A: 8.3M TinyStoriesV2 LR-Sweep Confound Audit (1,200 steps, hybrid bf16 WY) ===", flush=True)
        model_ctors = [
            ("StandardGPT-SwiGLU-8.3M", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672)),
            ("TrueDense-k1-8.2M",       lambda: CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64)),
            ("Kronecker-k2-8.3M",       lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85, chunk_size=64)),
            ("GeoSphere-k2-8.3M(S^21)", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64)),
        ]
        for mname, ctor in model_ctors:
            data["part1a_lr_audit_8m"].setdefault(mname, {})
            for lr in [1.5e-3, 3.0e-3, 5.0e-3]:
                key = f"lr={lr:.1e}"
                if key in data["part1a_lr_audit_8m"][mname]:
                    print(f"  [SKIP cached] {mname} {key}", flush=True)
                    continue
                row = train_model_bf16(f"{mname} ({key})", ctor, tr_data, va_data, steps=1200, batch_size=16, T1=256, lr=lr, seed=42)
                data["part1a_lr_audit_8m"][mname][key] = row
                save_results(out_path, data)

    if args.part in ("1b", "all"):
        print("\n=== PILLAR 1B: Deep-Thin 12L & 18L Zero-Norm Stability (~2.5-2.7M, 800 steps, lr=3e-3) ===", flush=True)
        deep_specs = [
            ("12L_GeoSphere-k2(0-Norm)",  lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=12, ff_expand=1.60, chunk_size=64)),
            ("12L_Kronecker-k2(RMSNorm)", lambda: CleanKroneckerDeltaNet(V, 144, 2, 8, n_layers=12, ff_expand=1.60, chunk_size=64)),
            ("12L_Kronecker-k2(NoNorm)",  lambda: make_nonorm_kronecker(V, 144, 2, 8, n_layers=12, ff_expand=1.60, chunk_size=64)),
            ("18L_GeoSphere-k2(0-Norm)",  lambda: GeoSphereDelta(V, 112, 2, 8, d_sphere=16, n_layers=18, ff_expand=1.75, chunk_size=64)),
            ("18L_Kronecker-k2(RMSNorm)", lambda: CleanKroneckerDeltaNet(V, 112, 2, 8, n_layers=18, ff_expand=1.75, chunk_size=64)),
            ("18L_Kronecker-k2(NoNorm)",  lambda: make_nonorm_kronecker(V, 112, 2, 8, n_layers=18, ff_expand=1.75, chunk_size=64)),
        ]
        for name, ctor in deep_specs:
            if name in data["part1b_deep_thin"]:
                print(f"  [SKIP cached] {name}", flush=True)
                continue
            row = train_model_bf16(name, ctor, tr_data, va_data, steps=800, batch_size=16, T1=256, lr=3.0e-3, seed=42)
            data["part1b_deep_thin"][name] = row
            save_results(out_path, data)

    if args.part in ("1c", "all"):
        print("\n=== PILLAR 1C: Dual-Manifold (GeoSphere x Muon) Calibration & 8.3M Head-to-Head ===", flush=True)
        # Step 1: Fast 300-step lr_muon calibration on 12L 2.66M GeoSphere so Muon is fairly tuned
        calib = data["part1c_dual_manifold"].setdefault("muon_lr_calib_2.6m", {})
        for lrm in [0.008, 0.015, 0.03]:
            ck = f"lr_muon={lrm:.3f}"
            if ck not in calib:
                row = train_model_bf16(
                    f"Calib-GeoSphere-2.6M ({ck})",
                    lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=12, ff_expand=1.60, chunk_size=64),
                    tr_data, va_data, steps=300, batch_size=16, T1=256, lr=3.0e-3,
                    optimizer_type="muon", lr_muon=lrm, seed=42,
                )
                calib[ck] = row
                save_results(out_path, data)

        # Pick best non-diverged lr_muon by 4x bpb
        valid_cal = [(float(k.split("=")[1]), v["bpb_4x_1024"]) for k, v in calib.items() if not v.get("diverged", True)]
        best_lr_muon = min(valid_cal, key=lambda kv: kv[1])[0] if valid_cal else 0.015
        data["part1c_dual_manifold"]["selected_lr_muon"] = best_lr_muon
        print(f"  Selected best lr_muon = {best_lr_muon} from calibration", flush=True)

        # Step 2: Full 1,200-step 8.3M Dual-Manifold vs Single-Manifold Muon vs Best AdamW
        runs8m = data["part1c_dual_manifold"].setdefault("runs_8m", {})
        dm_specs = [
            ("GeoSphere-k2-8.3M+Muon", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64), "geosphere_k2_8m_muon.pt"),
            ("Kronecker-k2-8.3M+Muon", lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85, chunk_size=64), None),
        ]
        for name, ctor, ckpt in dm_specs:
            if name in runs8m:
                print(f"  [SKIP cached] {name}", flush=True)
                continue
            row = train_model_bf16(
                name, ctor, tr_data, va_data, steps=1200, batch_size=16, T1=256, lr=3.0e-3,
                optimizer_type="muon", lr_muon=best_lr_muon, seed=42, save_ckpt=ckpt,
            )
            runs8m[name] = row
            save_results(out_path, data)

        # Also compute kill-gate summary after 1c/1d
        save_results(out_path, data)

    if args.part in ("1d", "all"):
        print("\n=== PILLAR 1D: Edge-LR & Matched-lr_muon Fair Follow-up Controls (8.3M, 1,200 steps) ===", flush=True)
        p1d = data.setdefault("part1d_edge_lr_followup", {})
        followup_specs = [
            ("StandardGPT-SwiGLU-8.3M (lr=7.5e-4)", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672), 7.5e-4, "adamw", 0.008, None),
            ("StandardGPT-SwiGLU-8.3M (lr=5.0e-4)", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672), 5.0e-4, "adamw", 0.008, None),
            ("StandardGPT-SwiGLU-8.3M+Muon(0.008)", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672), 1.5e-3, "muon", 0.008, None),
            ("StandardGPT-SwiGLU-8.3M+Muon(0.003,a1.5e-3)", lambda: StandardGPTSwiGLU(V, d_model=384, n_heads=8, n_layers=6, d_ff=672), 1.5e-3, "muon", 0.003, None),
            ("TrueDense-k1-8.2M (lr=7.5e-4)", lambda: CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64), 7.5e-4, "adamw", 0.008, None),
            ("TrueDense-k1-8.2M+Muon(0.003,a1.5e-3)", lambda: CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64), 1.5e-3, "muon", 0.003, None),
            ("Kronecker-k2-8.3M+Muon(0.003,a1.5e-3)", lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85, chunk_size=64), 1.5e-3, "muon", 0.003, None),
            ("Kronecker-k2-8.3M+Muon(0.005,a1.5e-3)", lambda: CleanKroneckerDeltaNet(V, 352, 2, 8, n_layers=6, ff_expand=1.85, chunk_size=64), 1.5e-3, "muon", 0.005, None),
            ("GeoSphere-k2-8.3M+Muon(0.003,a1.5e-3)", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64), 1.5e-3, "muon", 0.003, "geosphere_k2_8m_muon_low.pt"),
            ("GeoSphere-k2-8.3M+Muon(0.005,a1.5e-3)", lambda: GeoSphereDelta(V, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64), 1.5e-3, "muon", 0.005, None),
        ]
        for name, ctor, lr_val, opt_t, lrm, ckpt in followup_specs:
            if name in p1d:
                print(f"  [SKIP cached] {name}", flush=True)
                continue
            row = train_model_bf16(
                name, ctor, tr_data, va_data, steps=1200, batch_size=16, T1=256,
                lr=lr_val, optimizer_type=opt_t, lr_muon=lrm, seed=42, save_ckpt=ckpt,
            )
            p1d[name] = row
            save_results(out_path, data)

    # Always refresh kill-gate summary from all recorded 8.3M runs (1a + 1c + 1d)
    p1a = data.get("part1a_lr_audit_8m", {})
    p1c_runs = data.get("part1c_dual_manifold", {}).get("runs_8m", {})
    p1d_runs = data.get("part1d_edge_lr_followup", {})

    def best_of_dict(rows: list[dict], metric: str):
        valid = [r for r in rows if isinstance(r, dict) and not r.get("diverged", True) and metric in r]
        return min(valid, key=lambda r: r[metric]) if valid else None

    geo_adamw = best_of_dict(list(p1a.get("GeoSphere-k2-8.3M(S^21)", {}).values()), "bpb_4x_1024")
    gpt_adamw = best_of_dict(
        list(p1a.get("StandardGPT-SwiGLU-8.3M", {}).values())
        + [v for k, v in p1d_runs.items() if k.startswith("StandardGPT-SwiGLU-8.3M (")],
        "bpb_1x_256",
    )
    td_adamw = best_of_dict(
        list(p1a.get("TrueDense-k1-8.2M", {}).values())
        + [v for k, v in p1d_runs.items() if k.startswith("TrueDense-k1-8.2M (")],
        "bpb_4x_1024",
    )
    kr_adamw = best_of_dict(list(p1a.get("Kronecker-k2-8.3M", {}).values()), "bpb_4x_1024")
    geo_muon = best_of_dict(
        [v for k, v in p1c_runs.items() if "GeoSphere" in k]
        + [v for k, v in p1d_runs.items() if "GeoSphere" in k and "Muon" in k],
        "bpb_4x_1024",
    )
    kr_muon = best_of_dict(
        [v for k, v in p1c_runs.items() if "Kronecker" in k]
        + [v for k, v in p1d_runs.items() if "Kronecker" in k and "Muon" in k],
        "bpb_4x_1024",
    )
    td_muon = best_of_dict([v for k, v in p1d_runs.items() if "TrueDense" in k and "Muon" in k], "bpb_4x_1024")
    gpt_muon = best_of_dict([v for k, v in p1d_runs.items() if "StandardGPT" in k and "Muon" in k], "bpb_1x_256")
    data["kill_gates"] = {
        "gate_1a_geo_best_1x": geo_adamw["bpb_1x_256"] if geo_adamw else None,
        "gate_1a_geo_best_4x": geo_adamw["bpb_4x_1024"] if geo_adamw else None,
        "gate_1a_gpt_best_1x": gpt_adamw["bpb_1x_256"] if gpt_adamw else None,
        "gate_1a_truedense_best_4x": td_adamw["bpb_4x_1024"] if td_adamw else None,
        "gate_1a_kronecker_best_4x": kr_adamw["bpb_4x_1024"] if kr_adamw else None,
        "gate_1b_muon_geo_best_4x": geo_muon["bpb_4x_1024"] if geo_muon else None,
        "gate_1b_muon_geo_best_lr": geo_muon["lr_muon"] if geo_muon else None,
        "gate_1b_muon_kronecker_best_4x": kr_muon["bpb_4x_1024"] if kr_muon else None,
        "gate_1b_muon_kronecker_best_lr": kr_muon["lr_muon"] if kr_muon else None,
        "gate_1b_muon_truedense_best_4x": td_muon["bpb_4x_1024"] if td_muon else None,
        "gate_1b_muon_gpt_best_1x": gpt_muon["bpb_1x_256"] if gpt_muon else None,
        "gate_1b_muon_geo_q2_delta": geo_muon["q2_delta"] if geo_muon else None,
        "gate_1b_adamw_geo_q2_delta": geo_adamw["q2_delta"] if geo_adamw else None,
    }
    save_results(out_path, data)
    print("\nPillar 1 kill-gate summary:", json.dumps(data["kill_gates"], indent=2), flush=True)

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
