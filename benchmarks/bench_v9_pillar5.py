"""Phase 3 Pillar 5: Unified 'Living Memory' Engine (28.8M -> 16.4 MiB Q4_0-LS / 9.4 MiB Q2_LS Native CPU).

Merges ONLY mechanisms surviving Pillars 1-4:
  - Zero-Norm, Zero-RoPE Unit-RMS Hyperspherical GeoSphere-k2 (Pillar 1 + Pillar 4 Python/C++ & 8x win)
  - Dual-Manifold Muon optimizer calibrated for GeoSphere (Pillar 1: -0.0555 bpb win at FP32/Q4/Q3)
  - Native C++20 geosphere_stream_v2.exe: Lock-free SpinBarrier pool + AVX2 Q4_0-LS/Q2_LS x Q8_0
    (_mm256_maddubs_epi16) + parallel 2-pass chi + --save-brain/--load-brain + live --online-lr CPU adaptation.

Rejected mechanisms excluded by kill-gates:
  - GeoPatch dynamic patching (failed Pillar 4 kill-gate vs PureByte GeoSphere & BPE GPT)
  - Per-layer eager Riemannian-TTT (12.6x training slowdown & weaker in-domain LM vs linear GeoSphere;
    live adaptation on CPU is handled by O(1) chi + fast online CPU readout adaptation in C++20).
"""

import json
import math
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, set_seed
from bench_v9_pillar1 import evaluate_full
from bench_v9_pillar4 import build_mixed_english_code_corpus
from export_geosphere_v2 import export_geosphere_v2
from geospin import GeoSphereDelta
from models import count_params
from muon_opt import MuonAdamW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = proc.stdout.strip()
    print(out, flush=True)
    return out


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    results = {}

    # 1. Export Pillar 1's winning Dual-Manifold 8.3M TinyStoriesV2 model to Q4_0-LS & Q2_LS and benchmark v2 C++ engine
    print("\n=== PILLAR 5A: Export & Benchmark Dual-Manifold 8.3M on geosphere_stream_v2.exe ===", flush=True)
    export_geosphere_v2(
        ckpt_path="geosphere_k2_8m_muon_low.pt",
        prefix="geosphere_8m_muon",
        n_groups=352, k_factor=2, n_heads=8, n_layers=6, d_sphere=22, ff_expand=1.85,
        prompt_bytes=b"Once upon a time, a little girl named Lily went to the park with ",
        skip_fp32=False,
    )
    exe = str(Path("geosphere_stream_v2.exe").resolve())
    p5a_logs = {}
    p5a_logs["parity_8m_muon_q4_fp32act"] = run_cmd([exe, "geosphere_8m_muon_q4ls.bin", "geosphere_8m_muon_q4ref.bin", "--threads", "6", "--fp32-act", "--bench", "0"])
    p5a_logs["parity_8m_muon_q2_fp32act"] = run_cmd([exe, "geosphere_8m_muon_q2ls.bin", "geosphere_8m_muon_q2ref.bin", "--threads", "6", "--fp32-act", "--bench", "0"])
    p5a_logs["speed_8m_muon_q4_1T"] = run_cmd([exe, "geosphere_8m_muon_q4ls.bin", "geosphere_8m_muon_q4ref.bin", "--threads", "1", "--bench", "1024"])
    p5a_logs["speed_8m_muon_q4_4T"] = run_cmd([exe, "geosphere_8m_muon_q4ls.bin", "--threads", "4", "--bench", "2048"])
    p5a_logs["speed_8m_muon_q4_6T"] = run_cmd([exe, "geosphere_8m_muon_q4ls.bin", "--threads", "6", "--bench", "2048"])
    p5a_logs["speed_8m_muon_q2_6T"] = run_cmd([exe, "geosphere_8m_muon_q2ls.bin", "--threads", "6", "--bench", "2048"])
    p5a_logs["eval_8m_muon_fp32_16k"] = run_cmd([exe, "geosphere_8m_muon_fp32.bin", "--threads", "6", "--eval-bpb", "data/tinystories_v2_val.bin", "16383"])
    p5a_logs["eval_8m_muon_q4_16k"] = run_cmd([exe, "geosphere_8m_muon_q4ls.bin", "--threads", "6", "--eval-bpb", "data/tinystories_v2_val.bin", "16383"])
    p5a_logs["eval_8m_muon_q2_16k"] = run_cmd([exe, "geosphere_8m_muon_q2ls.bin", "--threads", "6", "--eval-bpb", "data/tinystories_v2_val.bin", "16383"])
    results["pillar5a_8m_dual_manifold_cpu"] = p5a_logs

    # 2. Train Unified 28.8M Living Memory Model (GeoSphere-k2 x Muon) on Real Mixed English + Python + C++ (~12 MB train)
    print("\n=== PILLAR 5B: Train 28.8M Dual-Manifold GeoSphere-k2 on Real Mixed English + Python + C++ ===", flush=True)
    tr_mix, va_mix, val_domains, meta = build_mixed_english_code_corpus(per_domain_train=4_000_000, per_domain_val=250_000)
    print(f"  Mixed corpus: train={meta['train_bytes']/1e6:.2f} MB | val={meta['val_bytes']/1e6:.2f} MB | {meta['domain_train_bytes']}", flush=True)

    # Save mixed validation stream and pure domain val streams for native C++20 CPU eval & online adaptation!
    Path("data/mixed_val.bin").write_bytes(va_mix)
    Path("data/val_python.bin").write_bytes(val_domains["python"])
    Path("data/val_cpp.bin").write_bytes(val_domains["cpp"])

    tr_t = torch.tensor(list(tr_mix), dtype=torch.long)
    va_t = torch.tensor(list(va_mix), dtype=torch.long)
    val_dom_t = {k: torch.tensor(list(v), dtype=torch.long) for k, v in val_domains.items()}

    V, T1, T4, T8 = 256, 256, 1024, 2048
    micro_bs, grad_accum = 8, 2  # eff_batch = 16
    steps = 1000
    seed = 42

    set_seed(seed)
    model = GeoSphereDelta(
        vocab_size=V, n_groups=576, k_factor=2, n_heads=8, d_sphere=24, n_layers=8, ff_expand=1.85, chunk_size=64
    ).to(DEVICE)
    n_params = count_params(model)
    assert 25_000_000 <= n_params <= 32_000_000, f"Unexpected param count: {n_params}"

    # Pre-flight causality & VRAM check
    model.eval()
    with torch.no_grad():
        xc = torch.randint(0, V, (1, 32), device=DEVICE)
        xc2 = xc.clone(); xc2[:, 16:] = (xc2[:, 16:] + 1) % V
        cdiff = (model(xc)[0][:, :16] - model(xc2)[0][:, :16]).abs().max().item()
        assert cdiff < 1e-5, f"28.8M causality leak: {cdiff}"
    print(f"  28.8M pre-flight OK | params={n_params/1e6:.3f}M | causal={cdiff:.1e}", flush=True)

    opt = MuonAdamW(model, lr_muon=0.0025, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    max_start = len(tr_t) - T1 - 1

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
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
        sched.step()
        if (step + 1) % 250 == 0:
            print(f"    [LivingMem-28.8M] step {step+1}/{steps} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    # Unaliased per-domain 1x/4x/8x evaluation + full quantization floor (Q4/Q3/Q2/Q1.58)
    model.eval()
    dom_1x = {k: round(eval_bpb(model, vt, T1, n_batches=10, batch_size=6), 4) for k, vt in val_dom_t.items()}
    dom_4x = {k: round(eval_bpb(model, vt, T4, n_batches=6, batch_size=2), 4) for k, vt in val_dom_t.items()}
    dom_8x = {k: round(eval_bpb(model, vt, T8, n_batches=4, batch_size=1), 4) for k, vt in val_dom_t.items()}
    # Measure Q4/Q3/Q2/S_act/S_w cleanly on English val (fast & deterministic)
    en_metrics = evaluate_full(model, val_dom_t["english"], T1=T1, T4=T4, T8=T8)
    ckpt_path = "living_mem_28m_muon.pt"
    torch.save(model.state_dict(), ckpt_path)
    results["pillar5b_28m_training"] = {
        "corpus": meta,
        "params": n_params,
        "train_sec": round(el, 1),
        "peak_vram_gb": peak_vram_gb,
        "macro_1x_256": round(sum(dom_1x.values()) / 3.0, 4),
        "macro_4x_1024": round(sum(dom_4x.values()) / 3.0, 4),
        "macro_8x_2048": round(sum(dom_8x.values()) / 3.0, 4),
        "domain_1x": dom_1x,
        "domain_4x": dom_4x,
        "domain_8x": dom_8x,
        "english_quant_audit": en_metrics,
    }
    print(
        f"  LivingMem-28.8M | {n_params/1e6:.3f}M | VRAM={peak_vram_gb:.2f}GB | {el:.1f}s | "
        f"macro 1x={results['pillar5b_28m_training']['macro_1x_256']:.4f} | "
        f"4x={results['pillar5b_28m_training']['macro_4x_1024']:.4f} | "
        f"8x={results['pillar5b_28m_training']['macro_8x_2048']:.4f} | dom4x={dom_4x} | "
        f"S_act={en_metrics['s_act']} S_w={en_metrics['s_w']}",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()

    # 3. Export 28.8M to Q4_0-LS (~16.4 MiB) & Q2_LS (~9.4 MiB) and run FULL Native CPU Living-Memory Verification!
    print("\n=== PILLAR 5C: Export 28.8M to 16 MiB Q4_0-LS & 9 MiB Q2_LS + Native CPU Living Memory Tests ===", flush=True)
    export_geosphere_v2(
        ckpt_path=ckpt_path,
        prefix="living_mem_28m",
        n_groups=576, k_factor=2, n_heads=8, n_layers=8, d_sphere=24, ff_expand=1.85,
        prompt_bytes=b"def compute_geodesic_step(m, u, eta):\n    # Project onto tangent",
        skip_fp32=True,  # save 110 MB disk; verify bit-exact parity directly against q4ref & q2ref!
    )
    p5c_logs = {}
    p5c_logs["parity_28m_q4_fp32act"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "living_mem_28m_q4ref.bin", "--threads", "6", "--fp32-act", "--bench", "0"])
    p5c_logs["parity_28m_q2_fp32act"] = run_cmd([exe, "living_mem_28m_q2ls.bin", "living_mem_28m_q2ref.bin", "--threads", "6", "--fp32-act", "--bench", "0"])
    p5c_logs["speed_28m_q4_1T"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "living_mem_28m_q4ref.bin", "--threads", "1", "--bench", "256"])
    p5c_logs["speed_28m_q4_4T"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "4", "--bench", "512"])
    p5c_logs["speed_28m_q4_6T"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "6", "--bench", "512"])
    p5c_logs["speed_28m_q2_6T"] = run_cmd([exe, "living_mem_28m_q2ls.bin", "--threads", "6", "--bench", "512"])

    # Continuous 16K Python eval on CPU: static fast chi vs live online fast-weight adaptation (--online-lr)!
    p5c_logs["eval_28m_q4_py16k_static"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "6", "--eval-bpb", "data/val_python.bin", "16383", "--online-lr", "0.0"])
    p5c_logs["eval_28m_q4_py16k_online"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "6", "--eval-bpb", "data/val_python.bin", "16383", "--online-lr", "0.08", "--save-brain", "living_mem_28m_py.brain"])
    p5c_logs["eval_28m_q2_py16k_static"] = run_cmd([exe, "living_mem_28m_q2ls.bin", "--threads", "6", "--eval-bpb", "data/val_python.bin", "16383", "--online-lr", "0.0"])

    # Exact bit-identical --save-brain / --load-brain continuity check on 28.8M Q4_0-LS!
    p5c_logs["brain_cont_full"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "4", "--bench", "0", "--ingest-text", "def fibonacci(n):\n    if n <= 1: return n\n    return fibonacci(n-1) + fibonacci(n-2)"])
    p5c_logs["brain_cont_part1"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "4", "--bench", "0", "--ingest-text", "def fibonacci(n):\n    if n <= 1: return n\n", "--save-brain", "living_mem_28m_fib.brain"])
    p5c_logs["brain_cont_part2"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "4", "--bench", "0", "--load-brain", "living_mem_28m_fib.brain", "--ingest-text", "    return fibonacci(n-1) + fibonacci(n-2)"])

    # Live generation samples on pure CPU (0 MB VRAM!) across English + Python
    p5c_logs["gen_28m_q4_english"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "6", "--gen", "Once upon a time, a little girl named Lily ", "180", "0.7", "0.9"])
    p5c_logs["gen_28m_q4_python"] = run_cmd([exe, "living_mem_28m_q4ls.bin", "--threads", "6", "--gen", "def parse_config(path):\n    ", "180", "0.7", "0.9"])
    results["pillar5c_28m_native_cpu"] = p5c_logs

    Path("results_v9_pillar5.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved results_v9_pillar5.json", flush=True)


if __name__ == "__main__":
    main()
