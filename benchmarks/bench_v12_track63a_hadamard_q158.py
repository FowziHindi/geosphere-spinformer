"""Phase 6 Track 6.3A: Hadamard-Muon (WHT-32) + Native 1.58-Bit Ternary STE QAT.

Identical TrueDense-k1 architecture (V=256, d_model=384=12*32, n_heads=8, n_layers=6, d_ff=512=16*32,
chunk_size=64, ~8.18M params) trained on TinyStoriesV2 under Muon(0.003, a1.5e-3), 1,200 steps:
  1. TD384-FP32          (1,200 FP32 steps + PTQ plain Q1.58 + zero-training PTQ WHT-32 Q1.58 probe)
  2. TD384-Q158-Plain    (600 FP32 warmup + 600 plain Q1.58 STE QAT, no WHT-32)
  3. TD384-Q158-Hadamard (600 FP32 warmup + 600 WHT-32 Hadamard Q1.58 STE QAT)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import deltaspin
from bench import DEVICE, eval_bpb, set_seed
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from gpu_watchdog import wait_until_healthy
from hadamard_quant import HadamardTrueDenseLM
from models import count_params
from muon_opt import MuonAdamW, quantize_ternary_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _packed_q158_mib(model: HadamardTrueDenseLM) -> float:
    """Compute theoretical packed 1.58-bit weight footprint (1.585 bits/wt + fp16 scale per 32 wts)."""
    hidden_wts = 0
    fp_bytes = 0
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2 and any(k in name for k in ("w_qkv", "w_o", "w_lag1", "w_gv", "w_ff_o")):
            hidden_wts += p.numel()
        else:
            fp_bytes += p.numel() * 2  # fp16 embeddings/head/norms
    q158_bytes = hidden_wts * (1.585 / 8.0) + (hidden_wts / 32.0) * 2.0
    return round((q158_bytes + fp_bytes) / (1024.0 ** 2), 2)


@torch.no_grad()
def eval_w158_deployed(model: HadamardTrueDenseLM, va_data: torch.Tensor, use_hadamard: bool, T4: int = 1024) -> dict:
    """Evaluate deployed ternary hidden weights (weight-only W1.58 AND strict W1.58A1.58)."""
    model.eval()
    prev_h, prev_q = model.use_hadamard, model.enable_qat
    try:
        # Weight-only deployed W1.58 (matches C++20 runtime with FP32/Q8 activations)
        model.set_quant_mode(use_hadamard=use_hadamard, enable_qat=False, force_ternary_eval=True, act_qfn=None)
        w158_4x = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
        # Strict W1.58A1.58 (both rotated activations and weights ternary per block-32)
        q_act = lambda t: quantize_ternary_ls(t, block_size=32)
        model.set_quant_mode(use_hadamard=use_hadamard, enable_qat=False, force_ternary_eval=True, act_qfn=q_act)
        w158a158_4x = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    finally:
        model.set_quant_mode(use_hadamard=prev_h, enable_qat=prev_q, force_ternary_eval=False, act_qfn=None)
    return {"w158_4x": w158_4x, "w158a158_4x": w158a158_4x}


def run_one(name: str, use_hadamard: bool, qat_start: int | None, tr_data, va_data, steps: int = 1200, seed: int = 42) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    set_seed(seed)
    model = HadamardTrueDenseLM(
        V, d_model=384, n_heads=8, n_layers=6, d_ff=512, chunk_size=64,
        use_hadamard=use_hadamard, enable_qat=False,
    ).to(DEVICE)
    n_params = count_params(model)
    packed_mib = _packed_q158_mib(model)

    opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        if qat_start is not None and step == qat_start:
            model.set_quant_mode(use_hadamard=use_hadamard, enable_qat=True)
            print(f"    [{name}] Enabled Q1.58 STE QAT (hadamard={use_hadamard}) at step {step}", flush=True)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 300 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    # Evaluate FP32 master + Q4/Q2/Q1.58 + deployed W1.58 (and WHT-32 PTQ probe for FP32 run!)
    sw_plain, sw_had = model.weight_outlier_stats()
    model.set_quant_mode(use_hadamard=False, enable_qat=False, force_ternary_eval=False)
    master_metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    dep = eval_w158_deployed(model, va_data, use_hadamard=use_hadamard, T4=T4)

    extra = {}
    if qat_start is None:
        extra["ptq_wht32_q158_probe"] = eval_w158_deployed(model, va_data, use_hadamard=True, T4=T4)

    row = {
        "params": n_params,
        "packed_q158_mib": packed_mib,
        "sec": round(el, 1),
        "peak_vram_gb": peak_gb,
        "sw_plain": sw_plain,
        "sw_had": sw_had,
        "master": master_metrics,
        "deployed_q158": dep,
        **extra,
    }
    print(
        f"  {name:22s} | {n_params/1e6:.3f}M (~{packed_mib:.2f}MiB) | VRAM={peak_gb:.2f}GB | "
        f"master 4x={master_metrics['bpb_4x_1024']:.4f} | W1.58={dep['w158_4x']:.4f} | W1.58A1.58={dep['w158a158_4x']:.4f} | "
        f"Sw={sw_plain}->{sw_had} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    tr_data, va_data, _ = load_tinystories_split()
    out = {"models": {}}
    out["models"]["TD384-FP32"] = run_one("TD384-FP32", False, None, tr_data, va_data)
    out["models"]["TD384-Q158-Plain"] = run_one("TD384-Q158-Plain", False, 600, tr_data, va_data)
    out["models"]["TD384-Q158-Hadamard"] = run_one("TD384-Q158-Hadamard", True, 600, tr_data, va_data)

    pl = out["models"]["TD384-Q158-Plain"]["deployed_q158"]["w158_4x"]
    hd = out["models"]["TD384-Q158-Hadamard"]["deployed_q158"]["w158_4x"]
    gates = {
        "hadamard_w158_4x": hd,
        "plain_w158_4x": pl,
        "wht32_gain_bpb": round(hd - pl, 4),
        "q158_le_1.18": hd <= 1.18,
        "beats_plain_by_003": (pl - hd) >= 0.03,
    }
    out["kill_gates"] = gates
    Path("results/results_v12_track63a_hadamard_q158.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v12_track63a_hadamard_q158.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
