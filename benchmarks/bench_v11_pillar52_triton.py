"""Phase 5 Pillar 5.2 Benchmark: Fused SRAM-Tiled Triton WY Kernel vs PyTorch Batched WY & FlashAttention.

Measures:
  1. Micro-kernel fwd (inference O(1) HBM) and fwd+bwd latency/VRAM across T in {256, 1024, 2048, 8192}.
  2. Full-model 1.15M clean no_grad prefill latency & peak VRAM at T=2048 and T=8192
     (TrueDense-k1-1.15M & GeoSphere-k2-1.15M with Triton vs PyTorch WY vs StandardGPT-1.16M FlashAttention).
  3. 28.7M training throughput (200-step wall-clock, extrapolated to 1,000 steps) + peak VRAM vs PyTorch WY
     and StandardGPT-SwiGLU-28.8M.
  4. Full 1,200-step 8.2M TrueDense-k1+Muon(0.003) parity check on TinyStoriesV2 (verifying bpb matches
     Phase 4's 3-seed baseline 4x = 1.0440 +- 0.0009).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import deltaspin
from bench import DEVICE, set_seed
from bench_v5_scale import load_offline_english_prose
from bench_v7_audit import CleanKroneckerDeltaNet, bench_prefill_len
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import StandardGPTSwiGLU, evaluate_full
from bench_v9_pillar4 import build_mixed_english_code_corpus
from geospin import GeoSphereDelta
from gpu_watchdog import wait_until_healthy
from models import StandardGPT, count_params
from muon_opt import MuonAdamW
from triton_wy import triton_wy_delta_rule, wy_delta_rule_ref

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _time_cuda_ms(fn, warmup: int = 4, iters: int = 12) -> tuple[float, float]:
    import statistics

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    ms = statistics.median(times)
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return round(ms, 3), round(vram_mb, 2)


def run_microkernel_bench() -> list[dict]:
    print("\n=== Pillar 5.2 Part A: Micro-Kernel Speedup & VRAM (bf16, H=8) ===", flush=True)
    configs = [
        (8, 8, 256, 46, 64),
        (2, 8, 1024, 46, 64),
        (2, 8, 2048, 46, 64),
        (1, 8, 8192, 46, 64),
        (2, 8, 2048, 64, 64),
        (1, 8, 8192, 64, 64),
    ]
    rows = []
    for B, H, T, Dh, L in configs:
        torch.cuda.empty_cache()
        q = F.normalize(torch.randn(B, H, T, Dh, device=DEVICE), dim=-1).bfloat16()
        k = F.normalize(torch.randn(B, H, T, Dh, device=DEVICE), dim=-1).bfloat16()
        v = torch.randn(B, H, T, Dh, device=DEVICE, dtype=torch.bfloat16)
        beta = (torch.sigmoid(torch.randn(B, H, T, device=DEVICE)) * 0.3 + 0.65).bfloat16()
        eta = (2.0 * torch.sigmoid(torch.randn(B, H, T, device=DEVICE))).bfloat16()

        iters = 8 if T <= 2048 else 4
        with torch.no_grad():
            ref_fwd_ms, ref_fwd_mb = _time_cuda_ms(lambda: wy_delta_rule_ref(q, k, v, beta, eta, chunk_size=L), warmup=2, iters=iters)
            tri_fwd_ms, tri_fwd_mb = _time_cuda_ms(lambda: triton_wy_delta_rule(q, k, v, beta, eta, chunk_size=L), warmup=3, iters=iters)

        def _bwd_call(fn):
            qt = q.detach().clone().requires_grad_(True)
            kt = k.detach().clone().requires_grad_(True)
            vt = v.detach().clone().requires_grad_(True)
            bt = beta.detach().clone().requires_grad_(True)
            et = eta.detach().clone().requires_grad_(True)
            o = fn(qt, kt, vt, bt, et, chunk_size=L)
            o.sum().backward()

        ref_fb_ms, ref_fb_mb = _time_cuda_ms(lambda: _bwd_call(wy_delta_rule_ref), warmup=2, iters=iters)
        tri_fb_ms, tri_fb_mb = _time_cuda_ms(lambda: _bwd_call(triton_wy_delta_rule), warmup=3, iters=iters)

        row = {
            "B": B, "H": H, "T": T, "Dh": Dh, "chunk_size": L,
            "ref_fwd_ms": ref_fwd_ms, "tri_fwd_ms": tri_fwd_ms, "fwd_speedup": round(ref_fwd_ms / max(tri_fwd_ms, 1e-6), 2),
            "ref_fwd_mb": ref_fwd_mb, "tri_fwd_mb": tri_fwd_mb,
            "ref_fb_ms": ref_fb_ms, "tri_fb_ms": tri_fb_ms, "fb_speedup": round(ref_fb_ms / max(tri_fb_ms, 1e-6), 2),
            "ref_fb_mb": ref_fb_mb, "tri_fb_mb": tri_fb_mb,
        }
        rows.append(row)
        print(
            f"  B={B} T={T:4d} Dh={Dh:2d} L={L} | "
            f"FWD: ref={ref_fwd_ms:6.2f}ms/{ref_fwd_mb:5.1f}MB vs tri={tri_fwd_ms:5.2f}ms/{tri_fwd_mb:5.1f}MB ({row['fwd_speedup']:4.2f}x) | "
            f"FWD+BWD: ref={ref_fb_ms:6.2f}ms/{ref_fb_mb:6.1f}MB vs tri={tri_fb_ms:5.2f}ms/{tri_fb_mb:5.1f}MB ({row['fb_speedup']:4.2f}x)",
            flush=True,
        )
        del q, k, v, beta, eta
        torch.cuda.empty_cache()
    return rows


def run_1m_prefill_bench() -> dict:
    print("\n=== Pillar 5.2 Part B: 1.15M Clean no_grad Prefill (2K / 8K) vs FlashAttention ===", flush=True)
    _, va_data, _ = load_offline_english_prose()
    V = 256
    specs = [
        ("StandardGPT-1.16M(FlashAttn)", lambda: StandardGPT(V, d_model=144, n_heads=6, n_layers=6, ff_mult=2.25)),
        ("TrueDense-k1-1.15M",           lambda: CleanKroneckerDeltaNet(V, 168, 1, 8, n_layers=4, ff_expand=1.44, chunk_size=64)),
        ("GeoSphere-k2-1.15M",           lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=4, ff_expand=2.26, chunk_size=64)),
    ]
    out = {}
    for name, ctor in specs:
        set_seed(42)
        model = ctor().to(DEVICE).eval()
        out[name] = {}
        modes = [(False, "pytorch_wy"), (True, "triton_wy")] if "StandardGPT" not in name else [(False, "flash_attn")]
        for use_tri, label in modes:
            deltaspin.USE_TRITON_WY = use_tri
            torch.cuda.empty_cache()
            # Steady-state GPU clock + JIT warmup at full 2K length
            with torch.no_grad():
                xw = va_data[:2048].unsqueeze(0).to(DEVICE)
                for _ in range(3):
                    _ = model(xw)
                torch.cuda.synchronize()
                del xw
            ms2, mb2 = bench_prefill_len(model, va_data, 2048)
            ms8, mb8 = bench_prefill_len(model, va_data, 8192)
            out[name][label] = {"p2k_ms": ms2, "p2k_mb": mb2, "p8k_ms": ms8, "p8k_mb": mb8}
            print(f"  {name:28s} [{label:10s}] (fp32) | 2K={ms2:6.2f}ms / {mb2:5.1f}MB | 8K={ms8:6.2f}ms / {mb8:5.1f}MB", flush=True)
            # Also measure bf16 Tensor-Core prefill
            def _bf16_len(L_val: int) -> tuple[float, float]:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x = va_data[:L_val].unsqueeze(0).to(DEVICE)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(3):
                        _ = model(x)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for _ in range(5):
                        _ = model(x)
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / 5.0
                mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                return round(ms, 2), round(mb, 1)

            b2ms, b2mb = _bf16_len(2048)
            b8ms, b8mb = _bf16_len(8192)
            out[name][f"{label}_bf16"] = {"p2k_ms": b2ms, "p2k_mb": b2mb, "p8k_ms": b8ms, "p8k_mb": b8mb}
            print(f"  {name:28s} [{label:10s}] (bf16) | 2K={b2ms:6.2f}ms / {b2mb:5.1f}MB | 8K={b8ms:6.2f}ms / {b8mb:5.1f}MB", flush=True)
        del model
        torch.cuda.empty_cache()
    deltaspin.USE_TRITON_WY = True
    return out


def _bench_train_steps(name: str, ctor, tr_t: torch.Tensor, steps: int = 200, use_triton: bool = True, lr_muon: float = 0.0025) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = use_triton
    set_seed(42)
    V, T1, micro_bs, grad_accum = 256, 256, 8, 2
    max_start = len(tr_t) - T1 - 1
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    opt = MuonAdamW(model, lr_muon=lr_muon, lr_adamw=1.5e-3, weight_decay=1e-2)

    # Warmup 5 steps (excluded from timing so Triton JIT compile doesn't skew wall-clock)
    model.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_t[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_t[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_t[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_t[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = loss_sum
        if (step + 1) % 100 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    extrap_1k = round(el * (1000.0 / steps), 1)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "params": n_params, "steps": steps, "sec": round(el, 2),
        "ms_per_step": round(el * 1000.0 / steps, 1),
        "extrap_1000_steps_sec": extrap_1k,
        "peak_vram_gb": peak_gb, "last_loss": round(last_loss, 4),
    }


def run_28m_train_bench() -> dict:
    print("\n=== Pillar 5.2 Part C: 28.7M Training Throughput (200 steps -> 1,000-step extrap) ===", flush=True)
    tr_mix, _, _, _ = build_mixed_english_code_corpus(per_domain_train=4_000_000, per_domain_val=250_000)
    tr_t = torch.tensor(list(tr_mix), dtype=torch.long)
    out = {}
    out["TrueDense-k1-28.7M_pytorch_wy"] = _bench_train_steps(
        "TD-28.7M pyWY", lambda: CleanKroneckerDeltaNet(256, 592, 1, 8, n_layers=8, ff_expand=1.70, chunk_size=64), tr_t, steps=100, use_triton=False
    )
    out["TrueDense-k1-28.7M_triton_wy"] = _bench_train_steps(
        "TD-28.7M triWY", lambda: CleanKroneckerDeltaNet(256, 592, 1, 8, n_layers=8, ff_expand=1.70, chunk_size=64), tr_t, steps=200, use_triton=True
    )
    out["StandardGPT-SwiGLU-28.8M"] = _bench_train_steps(
        "GPT-28.8M", lambda: StandardGPTSwiGLU(256, d_model=592, n_heads=8, n_layers=8, d_ff=1216), tr_t, steps=200, use_triton=False
    )
    deltaspin.USE_TRITON_WY = True
    py_s = out["TrueDense-k1-28.7M_pytorch_wy"]["ms_per_step"]
    tr_s = out["TrueDense-k1-28.7M_triton_wy"]["ms_per_step"]
    out["speedup_vs_pytorch_wy"] = round(py_s / max(tr_s, 1e-6), 2)
    print(
        f"  => 28.7M speedup vs PyTorch WY: {out['speedup_vs_pytorch_wy']:.2f}x "
        f"({py_s:.1f} -> {tr_s:.1f} ms/step, extrap 1K={out['TrueDense-k1-28.7M_triton_wy']['extrap_1000_steps_sec']}s, "
        f"GPT={out['StandardGPT-SwiGLU-28.8M']['ms_per_step']:.1f} ms/step)",
        flush=True,
    )
    return out


def run_8m_parity_train() -> dict:
    print("\n=== Pillar 5.2 Part D: Full 1,200-step 8.2M TrueDense-k1+Muon(0.003) Triton Parity Run ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    tr_data, va_data, _ = load_tinystories_split()
    deltaspin.USE_TRITON_WY = True
    V, T1, T4, T8, steps, micro_bs, grad_accum, seed = 256, 256, 1024, 2048, 1200, 8, 2, 42
    max_start = len(tr_data) - T1 - 1
    set_seed(seed)
    model = CleanKroneckerDeltaNet(V, 368, 1, 8, n_layers=6, ff_expand=1.60, chunk_size=64).to(DEVICE)
    n_params = count_params(model)
    opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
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
            print(f"    [TD-8.2M Triton s=42] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    row = {"params": n_params, "seed": seed, "sec": round(el, 1), "peak_vram_gb": peak_gb, **metrics}
    print(
        f"  [TD-8.2M Triton s=42] 1x={metrics['bpb_1x_256']:.4f} | 4x={metrics['bpb_4x_1024']:.4f} | "
        f"8x={metrics['bpb_8x_2048']:.4f} | Q4={metrics['q4_4x']:.4f} | Q2={metrics['q2_4x']:.4f} | "
        f"S_act={metrics['s_act']} | VRAM={peak_gb}GB ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    micro = run_microkernel_bench()
    prefill = run_1m_prefill_bench()
    train28 = run_28m_train_bench()
    td8 = run_8m_parity_train()

    td_p8k = prefill["TrueDense-k1-1.15M"]["triton_wy"]["p8k_ms"]
    py_p8k = prefill["TrueDense-k1-1.15M"]["pytorch_wy"]["p8k_ms"]
    fa_p8k = prefill["StandardGPT-1.16M(FlashAttn)"]["flash_attn"]["p8k_ms"]
    td_p8k_mb = prefill["TrueDense-k1-1.15M"]["triton_wy"]["p8k_mb"]
    fa_p8k_mb = prefill["StandardGPT-1.16M(FlashAttn)"]["flash_attn"]["p8k_mb"]
    extrap_28 = train28["TrueDense-k1-28.7M_triton_wy"]["extrap_1000_steps_sec"]

    gates = {
        "prefill_8k_speedup_vs_pywy": round(py_p8k / max(td_p8k, 1e-6), 2),
        "prefill_8k_ge_3x_pywy": (py_p8k / max(td_p8k, 1e-6)) >= 3.0,
        "beat_flashattn_8k_ms": td_p8k < fa_p8k,
        "beat_flashattn_8k_vram": td_p8k_mb < fa_p8k_mb,
        "train_28m_speedup_ge_2x": train28["speedup_vs_pytorch_wy"] >= 2.0,
        "train_28m_extrap_le_190s": extrap_28 <= 190.0,
        "td_8m_4x_matches_phase4": abs(td8["bpb_4x_1024"] - 1.0440) <= 0.015,
    }
    out = {
        "microkernel_bf16": micro,
        "prefill_1m": prefill,
        "train_28m": train28,
        "td_8m_triton_parity": td8,
        "kill_gates": gates,
    }
    Path("results/results_v11_pillar52_triton.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v11_pillar52_triton.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
