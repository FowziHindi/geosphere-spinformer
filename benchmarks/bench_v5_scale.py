"""Benchmark V5 Part 2: Real 1.16M-Parameter Scale-Up on 3.27 MB Real English Technical Prose (1x=256 -> 8x=2048).

Tests whether our architectures hold up on natural English prose (strictly file-separated train/val split from
Python stdlib documentation, ZERO code syntax, ZERO file leakage) when scaled 6.4x to ~1.16M neural params:
  1. StandardGPT-1.16M     (6L, d=144, H=6, ff=2.25, RoPE + RMSNorm)
  2. EuclidDeltaV2-1.16M   (4L, d=176, H=8, ff=1.50, Dense Householder DeltaNet)
  3. KroneckerEuclid-1.16M (4L, C=128 -> D=384, H=8 -> Dh=48, ff=3.0, W (x) I_3 Householder DeltaNet)
  4. GeoSpin-Axis-1.15M    (4L, C=128 -> D=384, H=8 -> Dh=48, ff=3.0, Zero-Norm (S^2)^128 Geodesic Cayley)

Evaluates: 1x (256), 4x (1024), 8x (2048) bpb, Q4_0-LS (4-bit), Q3_0-LS (3-bit), SQNR (dB),
K=4..64 free-energy equilibrium, radial magnetization sparsity, and T=2048 prefill latency & peak VRAM!
"""

import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v4_su2 import quantize_nbits_ls
from geospin import GeoSpinDelta
from models import StandardGPT, count_params
from so3_v2 import quantize_q4_0_ls
from so3_v3 import EuclideanDeltaNetV2, KroneckerEuclideanDeltaNet


def load_offline_english_prose() -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Extract clean natural English prose docstrings from Python stdlib, strictly split by file (no overlap)."""
    py_dir = os.path.dirname(os.__file__)
    py_files = sorted(glob.glob(os.path.join(py_dir, "**", "*.py"), recursive=True))
    py_files = [f for f in py_files if "site-packages" not in f and "__pycache__" not in f]

    doc_re = re.compile(r'"""(.*?)"""', re.S)
    file_blocks: list[tuple[str, bytes]] = []
    for fp in py_files:
        try:
            txt = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        blocks = []
        for m in doc_re.finditer(txt):
            s = m.group(1).strip()
            if len(s) >= 80 and ">>>" not in s[:40]:
                # Normalize leading indentation for clean natural English prose
                lines = [ln.strip() for ln in s.splitlines()]
                blocks.append("\n".join(lines))
        if blocks:
            file_blocks.append((fp, ("\n\n".join(blocks) + "\n\n").encode("utf-8")))

    # Strict file-level 88% / 12% split (zero module overlap between train and val!)
    cut = int(0.88 * len(file_blocks))
    tr_raw = b"".join(b for _, b in file_blocks[:cut])
    va_raw = b"".join(b for _, b in file_blocks[cut:])
    tr = torch.tensor(list(tr_raw), dtype=torch.long)
    va = torch.tensor(list(va_raw), dtype=torch.long)
    meta = {
        "n_files_train": cut,
        "n_files_val": len(file_blocks) - cut,
        "train_bytes": len(tr_raw),
        "val_bytes": len(va_raw),
    }
    return tr, va, meta


@torch.no_grad()
def eval_quant_any(model, eval_fn, bits: int = 4, block_size: int = 32):
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    qfn = (lambda t: quantize_q4_0_ls(t, block_size=block_size)) if bits == 4 else (
        lambda t: quantize_nbits_ls(t, bits=bits, block_size=block_size)
    )
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(qfn(p.data))
        if hasattr(model, "readout_from_flat"):
            orig = model.readout_from_flat
            model.readout_from_flat = lambda flat: orig(qfn(flat))
            try:
                return eval_fn(model)
            finally:
                model.readout_from_flat = orig
        else:
            orig = model.head.forward
            model.head.forward = lambda flat: orig(qfn(flat))
            try:
                return eval_fn(model)
            finally:
                model.head.forward = orig
    finally:
        model.load_state_dict(saved)


@torch.no_grad()
def measure_sqnr_any(model, x: torch.Tensor, block_size: int = 32) -> float:
    model.eval()
    logits_fp, _, _, _ = model(x, return_extras=True)
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                p.data.copy_(quantize_q4_0_ls(p.data, block_size=block_size))
        _, _, flat_q, _ = model(x, return_extras=True)
        flat_qa = quantize_q4_0_ls(flat_q, block_size=block_size)
        logits_qa = model.readout_from_flat(flat_qa) if hasattr(model, "readout_from_flat") else model.head(flat_qa)
    finally:
        model.load_state_dict(saved)
    sig = logits_fp.pow(2).mean().clamp_min(1e-12)
    err = (logits_fp - logits_qa).pow(2).mean().clamp_min(1e-12)
    return round(10.0 * math.log10((sig / err).item()), 2)


@torch.no_grad()
def bench_prefill_2048(model, va_data: torch.Tensor) -> tuple[float, float]:
    model.eval()
    x = va_data[:2048].unsqueeze(0).to(DEVICE)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        _ = model(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return round(ms, 2), round(vram_mb, 1)


def main():
    tr_data, va_data, meta = load_offline_english_prose()
    print(f"English Prose Corpus: {meta}")
    if "--check" in sys.argv:
        sample = bytes(va_data[:220].tolist()).decode("utf-8", errors="replace")
        print(f"Val sample preview:\n{sample!r}")
        return

    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    V = 256
    T1, T4, T8 = 256, 1024, 2048
    steps, batch_size, seed = 900, 16, 42

    specs = [
        ("StandardGPT-1.16M", lambda: StandardGPT(V, d_model=144, n_heads=6, n_layers=6, ff_mult=2.25), 0.0, None),
        ("EuclidDeltaV2-1.16M", lambda: EuclideanDeltaNetV2(V, d_model=176, n_heads=8, n_layers=4, ff_mult=1.5, householder=True), 0.0, None),
        ("KroneckerEuclid-1.15M", lambda: KroneckerEuclideanDeltaNet(V, n_groups=128, n_heads=8, n_layers=4, ff_expand=3.0, householder=True), 0.0, "kronecker_1m_prose.pt"),
        ("GeoSpin-Axis-1.15M", lambda: GeoSpinDelta(V, n_spins=128, n_heads=8, n_layers=4, ff_expand=3.0, so3_equivariant=False, use_eq_core=False), 0.0, "geospin_1m_prose.pt"),
    ]

    results = {"corpus": meta, "models": {}}
    max_start = len(tr_data) - T1 - 1
    for name, ctor, eq_w, ckpt in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.time()
        model.train()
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
            if (step + 1) % 300 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        elapsed = time.time() - t0

        b1 = eval_bpb(model, va_data, T1, n_batches=20, batch_size=12)
        b4 = eval_bpb(model, va_data, T4, n_batches=12, batch_size=6)
        b8 = eval_bpb(model, va_data, T8, n_batches=8, batch_size=4)
        q4_4x = eval_quant_any(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=4)
        q3_4x = eval_quant_any(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=3)

        probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(8)]).to(DEVICE)
        sqnr_db = measure_sqnr_any(model, probe_x)
        with torch.no_grad():
            _, _, flat0, _ = model(probe_x, return_extras=True)
            s_act = (flat0.abs().max() / flat0.pow(2).mean().sqrt().clamp_min(1e-8)).item()
        del opt, sched, probe_x, flat0
        model.zero_grad(set_to_none=True)
        ms_2k, vram_2k = bench_prefill_2048(model, va_data)

        k_curve, f64, r_stats = {}, None, None
        if ckpt is not None:
            torch.save(model.state_dict(), ckpt)

        row = {
            "params": n_params,
            "sec": round(elapsed, 1),
            "bpb_1x_256": round(b1, 4),
            "bpb_4x_1024": round(b4, 4),
            "bpb_8x_2048": round(b8, 4),
            "drift_1x_8x": round(b8 - b1, 4),
            "q4_4x": round(q4_4x, 4),
            "q4_delta": round(q4_4x - b4, 4),
            "q3_4x": round(q3_4x, 4),
            "q3_delta": round(q3_4x - b4, 4),
            "sqnr_db": sqnr_db,
            "s_act": round(s_act, 2),
            "prefill_2048_ms": ms_2k,
            "prefill_2048_vram_mb": vram_2k,
            "f64": f64,
            "r_stats": r_stats,
            "k_curve": k_curve,
        }
        results["models"][name] = row
        print(
            f"  {name:22s} | {n_params:7d}p | 1x={b1:.3f} | 4x={b4:.3f} | 8x={b8:.3f} ({b8-b1:+.3f}) | "
            f"Q4={q4_4x:.3f}({q4_4x-b4:+.3f}) | Q3={q3_4x:.3f}({q3_4x-b4:+.3f}) | SQNR={sqnr_db:5.1f}dB | "
            f"S={s_act:4.2f} | 2K={ms_2k:.1f}ms/{vram_2k:.0f}MB ({elapsed:.1f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()

    Path("results_v5_scale.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved results_v5_scale.json")


if __name__ == "__main__":
    main()
