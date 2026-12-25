"""Phase 4 Track 4B: Native 2-Bit Q2_LS Muon STE Quantization-Aware Training (8.3M TinyStoriesV2).

Schedule (1,200 steps, eff_batch=16, hybrid bf16 WY, MuonAdamW lr_muon=0.003 lr_adamw=1.5e-3, seed=42):
  - Steps 0..599   : clean FP32/bf16 Muon warmup.
  - Steps 600..1199: STE Q2_LS QAT (quantized 2-bit forward on all >=2D weights, exact Muon updates on FP32 masters).

Also saves clean FP32 TrueDense-k1-8.2M+Muon checkpoint (truedense_k1_8m_muon.pt) for C++20 TDK1 export.
Kill-gate 4B: Q2_LS degradation < +0.08 bpb (down from +0.283 TrueDense / +0.361 GeoSphere PTQ) and Q2 4x <= 1.12.
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from geospin import GeoSphereDelta
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW, quantize_q2_symmetric_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@contextmanager
def ste_q2_weights(model: torch.nn.Module, enabled: bool, block_size: int = 32):
    """Temporarily replace >=2D parameters with STE-quantized Q2_LS weights during forward pass.

    Note: saves detached FP32 master tensors and restores them with exact autograd pass-through
    (dL/dW_master = dL/dW_q) cleanly after backward via a manual tensor swap.
    """
    if not enabled:
        yield
        return
    masters = []
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2 and p.requires_grad:
                orig = p.data.clone()
                q = quantize_q2_symmetric_ls(orig, block_size=block_size)
                p.data.copy_(q)
                masters.append((p, orig))
    try:
        yield
    finally:
        with torch.no_grad():
            for p, orig in masters:
                p.data.copy_(orig)


def train_q2qat_one(name: str, ctor, tr_data: torch.Tensor, va_data: torch.Tensor, save_ckpt: str, qat_start: int = 600, steps: int = 1200, seed: int = 42) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    V, T1, T4, T8 = 256, 256, 1024, 2048
    micro_bs, grad_accum = 8, 2
    max_start = len(tr_data) - T1 - 1

    set_seed(seed)
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for step in range(steps):
        use_qat = (qat_start >= 0) and (step >= qat_start)
        if step == qat_start:
            print(f"    [{name}] Enabled STE Q2_LS QAT at step {step} (loss={loss_sum:.4f})", flush=True)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            # Manual STE: run forward+backward at W_q so grad flows cleanly into p.grad, then restore FP32 W_master!
            masters = []
            if use_qat:
                with torch.no_grad():
                    for p in model.parameters():
                        if p.ndim >= 2 and p.requires_grad:
                            orig = p.data.clone()
                            p.data.copy_(quantize_q2_symmetric_ls(orig, block_size=32))
                            masters.append((p, orig))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = model(xb)
                    loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
                loss.backward()
                loss_sum += loss.item()
            finally:
                if masters:
                    with torch.no_grad():
                        for p, orig in masters:
                            p.data.copy_(orig)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 300 == 0:
            print(f"    [{name}] step {step+1}/{steps} qat={use_qat} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    torch.save(model.state_dict(), save_ckpt)
    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    row = {"params": n_params, "sec": round(el, 1), "peak_vram_gb": peak_gb, "qat_start": qat_start, "ckpt": save_ckpt, **metrics}
    gate_ok = (metrics["q2_delta"] < 0.08) and (metrics["q2_4x"] <= 1.12)
    row["kill_gate_pass"] = gate_ok
    print(
        f"  {name:30s} | 1x={metrics['bpb_1x_256']:.4f} | 4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | "
        f"Q4={metrics['q4_4x']:.4f} | Q3={metrics['q3_4x']:.4f} | Q2={metrics['q2_4x']:.4f}({metrics['q2_delta']:+.4f}) | "
        f"Q1.58={metrics['q158_4x']:.4f} | S_act={metrics['s_act']} | GATE={'PASS' if gate_ok else 'FAIL'} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    tr_data, va_data, meta = load_tinystories_split()
    p1 = json.loads(Path("results_v9_pillar1.json").read_text(encoding="utf-8"))
    ref_td = p1["part1d_edge_lr_followup"]["TrueDense-k1-8.2M+Muon(0.003,a1.5e-3)"]
    ref_gs = p1["part1d_edge_lr_followup"]["GeoSphere-k2-8.3M+Muon(0.003,a1.5e-3)"]

    out = {
        "corpus": meta,
        "ptq_baselines": {
            "TrueDense-k1-8.2M+Muon(PTQ)": {"bpb_4x_1024": ref_td["bpb_4x_1024"], "q2_4x": ref_td["q2_4x"], "q2_delta": ref_td["q2_delta"]},
            "GeoSphere-k2-8.3M+Muon(PTQ)": {"bpb_4x_1024": ref_gs["bpb_4x_1024"], "q2_4x": ref_gs["q2_4x"], "q2_delta": ref_gs["q2_delta"]},
        },
        "models": {},
    }

    specs = [
        ("TrueDense-k1-8.2M+Muon(FP32ckpt)", lambda: CleanKroneckerDeltaNet(256, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64), "truedense_k1_8m_muon.pt", -1),
        ("TrueDense-k1-8.2M+Muon-Q2QAT",     lambda: CleanKroneckerDeltaNet(256, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64), "truedense_k1_8m_q2qat.pt", 600),
        ("GeoSphere-k2-8.3M+Muon-Q2QAT",     lambda: GeoSphereDelta(256, 352, 2, 8, d_sphere=22, n_layers=6, ff_expand=1.85, chunk_size=64), "geosphere_k2_8m_q2qat.pt", 600),
    ]
    for name, ctor, ckpt, qstart in specs:
        out["models"][name] = train_q2qat_one(name, ctor, tr_data, va_data, save_ckpt=ckpt, qat_start=qstart)

    Path("results_v10_track4b_q2qat.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v10_track4b_q2qat.json", flush=True)


if __name__ == "__main__":
    main()
