"""Engineering Track (Non-Research Headline): Native 1.58-Bit Multiply-Free AVX2 qmode=3 Benchmarks.

Trains and exports two plain Q1.58 STE QAT TrueDense-k1 models (zero Hadamard overhead) into the
conversation scratch dir (keeps repo clean of .pt/.bin files), then measures live C++20 pure-CPU
(0 MB VRAM, 6T) parity, throughput (B/s, ms/B), weight RAM, and 16K continuous validation bpb:
  1. TD384-Q158 (8.211M, d=384, H=8, 6L, d_ff=512, Muon 0.003, 600+600 QAT) -> Q4 vs Q1.58 CPU speedup
  2. TD512-Q158 (~16.35M, d=512, H=8, 7L, d_ff=640, Muon 0.0025, 600+600 QAT) -> iso-memory ~5 MiB vs 8.2M Q4
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _sub in ("src", "benchmarks", "tools"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

import deltaspin
from bench import DEVICE, eval_bpb, set_seed
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from export_geosphere_v2 import export_truedense_v2
from gpu_watchdog import wait_until_healthy
from hadamard_quant import HadamardTrueDenseLM
from models import count_params
from muon_opt import MuonAdamW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SCRATCH = Path(r"C:\Users\pc\.gemini\antigravity\brain\b99b904f-9f8b-4bdb-a51c-cab4f55f9391\scratch\eng_q158")
PROMPT = b"Once upon a time, a little girl named Lily went to the park with "


def compile_engine(exe_path: Path) -> None:
    env = dict(os.environ)
    env["PATH"] = r"C:\msys64\ucrt64\bin;" + env.get("PATH", "")
    flags = [
        "g++", "-O3", "-march=native", "-mavx2", "-mfma", "-mf16c",
        "-pthread", "-std=c++20", "-static", "-Wall", "-Wextra", "-Werror",
        str(ROOT / "cpp" / "geosphere_stream_v2.cpp"), "-o", str(exe_path),
    ]
    subprocess.run(flags, env=env, check=True)
    print(f"Compiled {exe_path}", flush=True)


def run_cpp_probe(exe: Path, bin_path: Path, ref_path: Path, val_bin: Path, threads: int = 6, gen_n: int = 0) -> dict:
    # 1. Parity check (--fp32-act vs PyTorch exact rowwise reference)
    p_par = subprocess.run(
        [str(exe), str(bin_path), str(ref_path), "--fp32-act", "--threads", str(threads), "--bench", "0"],
        capture_output=True, text=True, check=True,
    )
    m_err = re.search(r"max_err=([0-9.eE+-]+)", p_par.stdout)
    m_top = re.search(r"top1=(\d+)/(\d+)", p_par.stdout)
    m_ram = re.search(r"live_weight_RAM=([0-9.]+) KiB", p_par.stdout)
    m_st = re.search(r"brain_state=([0-9.]+) KiB", p_par.stdout)
    max_err = float(m_err.group(1)) if m_err else None
    top1 = m_top.group(0) if m_top else None

    # 2. Pure-CPU quantized-activation (Q8_0) speed benchmark (--bench 2048)
    p_spd = subprocess.run(
        [str(exe), str(bin_path), "--threads", str(threads), "--bench", "2048"],
        capture_output=True, text=True, check=True,
    )
    m_bps = re.search(r"([0-9.]+) B/s", p_spd.stdout)
    m_msb = re.search(r"([0-9.]+) ms/B", p_spd.stdout)

    # 3. Continuous 16,383-byte validation bpb on TinyStoriesV2 val.bin
    p_ev = subprocess.run(
        [str(exe), str(bin_path), "--threads", str(threads), "--bench", "0", "--eval-bpb", str(val_bin), "16383"],
        capture_output=True, text=True, check=True,
    )
    m_bpb = re.search(r"bpb=([0-9.]+)", p_ev.stdout)
    m_ebps = re.search(r"([0-9.]+) B/s", p_ev.stdout)

    out = {
        "file_mib": round(bin_path.stat().st_size / (1024.0 ** 2), 2),
        "live_weight_kib": float(m_ram.group(1)) if m_ram else None,
        "state_kib": float(m_st.group(1)) if m_st else None,
        "parity_max_err": max_err,
        "parity_top1": top1,
        "bench_bps": float(m_bps.group(1)) if m_bps else None,
        "bench_ms_per_b": float(m_msb.group(1)) if m_msb else None,
        "eval_16k_bpb": float(m_bpb.group(1)) if m_bpb else None,
        "eval_16k_bps": float(m_ebps.group(1)) if m_ebps else None,
    }
    if gen_n > 0:
        p_gen = subprocess.run(
            [str(exe), str(bin_path), "--threads", str(threads), "--bench", "0", "--gen", "Once upon a time, ", str(gen_n), "0.7", "0.9"],
            capture_output=True, text=True, check=True,
        )
        out["sample_gen"] = p_gen.stdout.strip()[-320:]
    return out


def train_export_bench(
    name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    lr_muon: float,
    tr_data,
    va_data,
    exe: Path,
    val_bin: Path,
    steps: int = 1200,
    qat_start: int = 600,
    seed: int = 42,
    gen_n: int = 0,
) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    set_seed(seed)
    model = HadamardTrueDenseLM(
        V, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
        chunk_size=64, use_hadamard=False, enable_qat=False,
    ).to(DEVICE)
    n_params = count_params(model)
    print(f"\n=== [{name}] d={d_model} H={n_heads} L={n_layers} d_ff={d_ff} params={n_params/1e6:.3f}M lr_muon={lr_muon} ===", flush=True)

    opt = MuonAdamW(model, lr_muon=lr_muon, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        if step == qat_start:
            model.set_quant_mode(use_hadamard=False, enable_qat=True)
            print(f"    [{name}] Enabled plain Q1.58 STE QAT at step {step}", flush=True)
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

    # Save checkpoint in scratch dir
    ckpt = SCRATCH / f"{name.lower()}.pt"
    torch.save(model.state_dict(), ckpt)

    # Evaluate FP32 master + deployed weight-only W1.58 across 1x/4x/8x
    model.set_quant_mode(use_hadamard=False, enable_qat=False, force_ternary_eval=False)
    master = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    model.set_quant_mode(use_hadamard=False, enable_qat=False, force_ternary_eval=True)
    w158_1x = round(eval_bpb(model, va_data, T1, n_batches=20, batch_size=8), 4)
    w158_4x = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    w158_8x = round(eval_bpb(model, va_data, T8, n_batches=8, batch_size=2), 4)
    model.set_quant_mode(use_hadamard=False, enable_qat=False, force_ternary_eval=False)
    del model, opt, sched
    torch.cuda.empty_cache()

    prefix = str(SCRATCH / name.lower())
    export_truedense_v2(
        str(ckpt), prefix, n_groups=d_model, n_heads=n_heads, n_layers=n_layers,
        ff_expand=float(d_ff) / d_model, prompt_bytes=PROMPT, skip_fp32=True,
        d_ff=d_ff, export_q158=True,
    )

    cpp_q4 = run_cpp_probe(exe, Path(f"{prefix}_q4ls.bin"), Path(f"{prefix}_q4ref.bin"), val_bin, threads=6)
    cpp_q158 = run_cpp_probe(exe, Path(f"{prefix}_q158ls.bin"), Path(f"{prefix}_q158ref.bin"), val_bin, threads=6, gen_n=gen_n)
    speedup = round(cpp_q158["bench_bps"] / max(cpp_q4["bench_bps"], 1e-6), 3)

    print(
        f"  [{name}] {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | {el:.1f}s | W1.58 1x/4x/8x={w158_1x:.4f}/{w158_4x:.4f}/{w158_8x:.4f}\n"
        f"    C++ Q4   : {cpp_q4['file_mib']:.2f} MiB | {cpp_q4['bench_bps']:.1f} B/s | 16K={cpp_q4['eval_16k_bpb']:.4f} | err={cpp_q4['parity_max_err']:.2e} ({cpp_q4['parity_top1']})\n"
        f"    C++ Q1.58: {cpp_q158['file_mib']:.2f} MiB | {cpp_q158['bench_bps']:.1f} B/s ({speedup:.2f}x vs Q4) | 16K={cpp_q158['eval_16k_bpb']:.4f} | err={cpp_q158['parity_max_err']:.2e} ({cpp_q158['parity_top1']})",
        flush=True,
    )
    return {
        "params": n_params,
        "config": {"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff, "lr_muon": lr_muon},
        "train_sec": round(el, 1),
        "peak_vram_gb": peak_gb,
        "pytorch_master": master,
        "pytorch_w158": {"bpb_1x_256": w158_1x, "bpb_4x_1024": w158_4x, "bpb_8x_2048": w158_8x},
        "cpp_q4ls_6t": cpp_q4,
        "cpp_q158ls_6t": cpp_q158,
        "q158_vs_q4_speedup": speedup,
    }


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    exe = SCRATCH / "geosphere_stream_v2.exe"
    compile_engine(exe)
    tr_data, va_data, _ = load_tinystories_split()
    val_bin = ROOT / "data" / "tinystories_v2_val.bin"
    assert val_bin.exists(), f"Missing {val_bin}"

    out = {"track": "Engineering Track (qmode=3 AVX2 0-mul ternary _mm256_sign_epi8 + _mm256_sad_epu8)", "models": {}}
    out["models"]["TD384-Q158"] = train_export_bench(
        "TD384_Q158", 384, 8, 6, 512, 0.003, tr_data, va_data, exe, val_bin, gen_n=0,
    )
    out["models"]["TD512-Q158"] = train_export_bench(
        "TD512_Q158", 512, 8, 7, 640, 0.0025, tr_data, va_data, exe, val_bin, gen_n=180,
    )

    td384 = out["models"]["TD384-Q158"]
    td512 = out["models"]["TD512-Q158"]
    out["summary"] = {
        "iso_memory_q4_8m_mib": td384["cpp_q4ls_6t"]["file_mib"],
        "iso_memory_q158_16m_mib": td512["cpp_q158ls_6t"]["file_mib"],
        "td384_q158_mib": td384["cpp_q158ls_6t"]["file_mib"],
        "td384_q158_vs_q4_speedup": td384["q158_vs_q4_speedup"],
        "td512_q158_16k_gain_vs_td384_q4": round(td512["cpp_q158ls_6t"]["eval_16k_bpb"] - td384["cpp_q4ls_6t"]["eval_16k_bpb"], 4),
    }
    Path(ROOT / "results" / "results_v14_eng_q158_cpp.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v14_eng_q158_cpp.json | SUMMARY={out['summary']}", flush=True)


if __name__ == "__main__":
    main()
