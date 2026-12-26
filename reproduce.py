"""Reproducibility CLI entry point for geosphere-spinformer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

COMMANDS = [
    ("Smoke tests (invariants + T=0..3 + watchdog + C++20 GSP8/TDK1 parity + BRN3 + noise gate)", "python reproduce.py --smoke"),
    ("Download TinyStoriesV2-GPT4-valid.txt (~22.5 MB)", "python tools/download_data.py"),
    ("Hardware thermal/RAM/AC watchdog check", "python tools/gpu_watchdog.py --once"),
    ("Pillar 1 (8.3M LR audit, 12L/18L, Muon Dual-Manifold, Q2 floor)", "python benchmarks/bench_v9_pillar1.py --part all"),
    ("Pillar 2 (Riemannian-TTT 1M norm, Overwrite MQAR, 64K live stream)", "python benchmarks/bench_v9_pillar2.py"),
    ("Pillar 3 (Loxo-Cayley A5 & GeoDEQ O(1)-VRAM 2-hop recall)", "python benchmarks/bench_v9_pillar3.py"),
    ("Pillar 4 (GeoPatch vs PureByte GeoSphere vs BPE GPT, 70 TFLOPs)", "python benchmarks/bench_v9_pillar4.py"),
    ("Pillar 5 (28.8M GeoSphere-k2+Muon & C++20 v2.1 CPU benchmarks)", "python benchmarks/bench_v9_pillar5.py"),
    ("Pillar 5 Controls (matched 28.7M TrueDense+Muon & 28.8M StandardGPT+Muon)", "python benchmarks/bench_v9_pillar5_controls.py"),
    ("Phase 4 Track 4A (A5 QAT4 reproducibility test & Contractive GeoDEQ K=2..64)", "python benchmarks/bench_v10_track4a.py"),
    ("Phase 4 Track 4B (8.3M native Q2_LS Muon STE QAT)", "python benchmarks/bench_v10_track4b_q2qat.py"),
    ("Phase 4 Track 4C.1 (Hybrid TrueDense-k1 + Riemannian-TTT MQAR & 8.2M LM)", "python benchmarks/bench_v10_track4c_hybrid.py"),
    ("Phase 4 Track 4D (3-seed 8.3M Muon TrueDense-k1 vs GeoSphere-k2)", "python benchmarks/bench_v10_track4d_3seed.py"),
    ("Phase 5 Pillar 5.1 (Cartan-DeltaNet A5, Overwrite MQAR, 8.2M Muon LM)", "python benchmarks/bench_v11_pillar51_cartan.py"),
    ("Phase 5 Pillar 5.2 (Fused SRAM-Tiled Triton WY kernel vs PyTorch WY & FlashAttention)", "python benchmarks/bench_v11_pillar52_triton.py"),
    ("Phase 5 Pillar 5.3A (Anchor-Once Equilibrium-LM O(1)-VRAM test-time scaling)", "python benchmarks/bench_v11_pillar53_eq_lm.py"),
    ("Phase 6 Tracks 6.1 & 6.2 (Muon-State DeltaNet & Asymmetric Poly2/SwiGLU-Lift Triton WY)", "python benchmarks/bench_v12_track61_62_fastmem.py"),
    ("Phase 6 Track 6.3A (Hadamard-Muon WHT-32 & Plain Native 1.58-Bit Ternary STE QAT)", "python benchmarks/bench_v12_track63a_hadamard_q158.py"),
    ("Phase 6 Track 6.3B (Near-Identity Paired Reflections on 60-state A5, 3 seeds)", "python benchmarks/bench_v12_track63b_a5_nearid.py"),
    ("Phase 7 Pillar 7A (Self-Referential Picard-DeltaNet Register VM, MQAR & 8.2M LM)", "python benchmarks/bench_v13_pillar7a_picard.py"),
    ("Phase 7 Pillar 7B (Resolvent-DeltaNet Zero-Write Multi-Hop & 8.2M LM)", "python benchmarks/bench_v13_pillar7b_resolvent.py"),
    ("Phase 7 Pillar 7C (Delta-Episodic WY-12.5%, 16K 50-Needle MinMax Index & 8.2M LM)", "python benchmarks/bench_v13_pillar7c_episodic.py"),
    ("Engineering Track v14 (qmode=3 AVX2 0-mul ternary C++20 kernel, 8.2M & iso-RAM 16.4M)", "python benchmarks/bench_v14_eng_q158_cpp.py"),
    ("Phase 8 Pillar 8A (Hindsight-Distilled Episodic Utility & fixed-seed ablation)", "python benchmarks/bench_v15_pillar8a_hindsight.py"),
    ("Phase 8 Pillar 8B (Spherical-Cap Geodesic Branch-and-Bound Index, 16K/64K needles)", "python benchmarks/bench_v15_pillar8b_spherical.py"),
]


def _bench_env() -> dict[str, str]:
    env = dict(os.environ)
    paths = [str(ROOT / "src"), str(ROOT / "benchmarks"), str(ROOT / "tools")]
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(paths + ([prev] if prev else []))
    return env


def run_smoke() -> int:
    env = _bench_env()
    print("=== [1/2] Running tools/gpu_watchdog.py --once ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "gpu_watchdog.py"), "--once"], env=env, cwd=ROOT)
    print("\n=== [2/2] Running tests/test_invariants.py ===", flush=True)
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "test_invariants.py")], env=env, cwd=ROOT)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test and reproduce geosphere-spinformer results.")
    ap.add_argument("--smoke", action="store_true", help="Run fast CPU invariant, watchdog, and C++20 parity tests.")
    ap.add_argument("--list", action="store_true", help="Print commands mapped to every reported benchmark table.")
    args = ap.parse_args()

    if args.list or not args.smoke:
        for label, cmd in COMMANDS:
            print(f"- {label}:\n    {cmd}")
        if not args.smoke:
            return 0
    return run_smoke()


if __name__ == "__main__":
    sys.exit(main())
