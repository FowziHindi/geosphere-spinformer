"""Invariant & end-to-end verification suite for geosphere-spinformer.

Runs cleanly with either `pytest` or `python tests/test_invariants.py`.
Checks:
  1. Mathematical invariants (causality, norm bounds, WY/scan/stream parity, analytic grads) across all core modules.
  2. Short-sequence boundary handling (T in 0, 1, 2, 3).
  3. gpu_watchdog health evaluation logic.
  4. End-to-end synthetic export -> C++20 compile -> FP32/Q4_0-LS/Q2_LS parity -> BRN3 split continuity.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("src", "benchmarks", "tools"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import asymmetric_delta  # noqa: E402
import cartan_delta  # noqa: E402
import deltaspin  # noqa: E402
import episodic_delta  # noqa: E402
import equilibrium_lm  # noqa: E402
import geodeq  # noqa: E402
import geopatch  # noqa: E402
import geospin  # noqa: E402
import gpu_watchdog  # noqa: E402
import hadamard_quant  # noqa: E402
import hindsight_episodic  # noqa: E402
import hybrid_ttt  # noqa: E402
import loxo_cayley  # noqa: E402
import models  # noqa: E402
import muon_opt  # noqa: E402
import muon_state  # noqa: E402
import picard_delta  # noqa: E402
import resolvent_delta  # noqa: E402
import riemannian_ttt  # noqa: E402
import spherical_index  # noqa: E402
import triton_wy  # noqa: E402
from bench_v7_audit import CleanKroneckerDeltaNet  # noqa: E402
from export_geosphere_v2 import export_geosphere_v2, export_truedense_v2  # noqa: E402


def test_core_self_checks() -> None:
    models.self_check()
    triton_wy.self_check()
    deltaspin.self_check()
    cartan_delta.self_check()
    equilibrium_lm.self_check()
    muon_state.self_check()
    asymmetric_delta.self_check()
    hadamard_quant.self_check()
    picard_delta.self_check()
    resolvent_delta.self_check()
    episodic_delta.self_check()
    hindsight_episodic.self_check()
    spherical_index.self_check()
    geospin.self_check()
    muon_opt.self_check()
    riemannian_ttt.self_check()
    loxo_cayley.self_check()
    geodeq.self_check()
    geopatch.self_check()
    hybrid_ttt.self_check()


def test_short_sequence_boundaries() -> None:
    torch.manual_seed(0)
    specs = [
        ("GeoSphereDelta", geospin.GeoSphereDelta(32, 32, 2, 4, d_sphere=8, n_layers=2, ff_expand=1.5)),
        ("CartanDeltaNet", cartan_delta.CartanDeltaNet(32, d_model=32, n_heads=4, n_layers=2, r_reflections=2, ff_expand=1.5, chunk_size=16)),
        ("EquilibriumLM", equilibrium_lm.EquilibriumLM(32, d_model=32, n_heads=4, n_front=1, ff_expand=1.5, chunk_size=16, k_max=4, eps_halt=0.0)),
        ("MuonStateDeltaNet", muon_state.MuonStateDeltaNet(32, d_model=32, n_heads=4, n_layers=2, ff_expand=1.5, chunk_size=16, polar_mode="cubic")),
        ("AsymmetricLiftDeltaNet", asymmetric_delta.AsymmetricLiftDeltaNet(32, d_model=32, n_heads=4, n_layers=2, lift_type="swiglu", lift_mult=2, ff_expand=1.5, chunk_size=16)),
        ("PicardDeltaNet", picard_delta.PicardDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, d_fb=32, chunk_size=16, n_picard=2)),
        ("ResolventDeltaNet", resolvent_delta.ResolventDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, n_hops=4)),
        ("EpisodicDeltaNet", episodic_delta.EpisodicDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=2)),
        ("HindsightEpisodicDeltaNet", hindsight_episodic.HindsightEpisodicDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=2)),
        ("RiemannianTTTDelta", riemannian_ttt.RiemannianTTTDelta(32, 32, 2, 4, d_sphere=8, n_layers=1, ff_expand=1.5)),
        ("HybridTrueDenseTTT", hybrid_ttt.HybridTrueDenseTTT(32, d_model=32, n_heads=4, n_layers=3, ttt_layers=(1,), d_sphere=8, chunk_size=16)),
        ("GeoDEQModel", geodeq.GeoDEQModel(32, 32, 2, 4, d_sphere=8, ff_expand=1.5)),
        ("GeoPatchModel", geopatch.GeoPatchModel(vocab_size=32, byte_groups=16, byte_k=2, byte_heads=4, byte_dsphere=8, byte_enc_layers=1, byte_dec_layers=1, core_groups=16, core_k=2, core_heads=4, core_dsphere=8, core_layers=1)),
    ]
    for name, m in specs:
        m.eval()
        with torch.no_grad():
            for T in (0, 1, 2, 3):
                x = torch.randint(0, 32, (1, T))
                out = m(x)
                lg = out[0] if isinstance(out, tuple) else out
                assert lg.shape == (1, T, 32), f"{name} bad shape at T={T}: {tuple(lg.shape)}"
                if T > 0:
                    assert torch.isfinite(lg).all(), f"{name} non-finite logits at T={T}"


def test_gpu_watchdog_logic() -> None:
    healthy = {
        "gpu": {"temp_c": 58.0, "hw_thermal_throttle": False, "sw_thermal_throttle": False},
        "ram_free_gb": 6.4,
        "ac_online": True,
        "battery_pct": 85,
    }
    ok, reasons = gpu_watchdog.evaluate_health(healthy, max_temp=82.0, min_free_ram_gb=1.5, require_ac=True)
    assert ok and not reasons, f"Expected healthy, got {reasons}"

    hot = {
        "gpu": {"temp_c": 86.0, "hw_thermal_throttle": True, "sw_thermal_throttle": False},
        "ram_free_gb": 0.9,
        "ac_online": False,
        "battery_pct": 22,
    }
    ok2, reasons2 = gpu_watchdog.evaluate_health(hot, max_temp=82.0, min_free_ram_gb=1.5, require_ac=True)
    assert not ok2 and len(reasons2) == 4, f"Expected 4 alerts, got {reasons2}"


def test_cpp_engine_parity_and_brn3_continuity() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        print("SKIP C++ parity test: g++ not found on PATH")
        return

    cpp_src = ROOT / "cpp" / "geosphere_stream_v2.cpp"
    assert cpp_src.exists(), f"Missing {cpp_src}"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        exe = tmp / ("geosphere_stream_v2.exe" if os.name == "nt" else "geosphere_stream_v2")
        flags = [gxx, "-O2", "-march=native", "-mavx2", "-mfma", "-mf16c", "-pthread", "-std=c++20", "-Wall", "-Wextra"]
        if os.name == "nt":
            flags.append("-static")
        flags += [str(cpp_src), "-o", str(exe)]
        comp = subprocess.run(flags, capture_output=True, text=True)
        if comp.returncode != 0:
            # Fallback for virtualized CPUs lacking AVX2/F16C in CI containers
            flags_fb = [gxx, "-O2", "-pthread", "-std=c++20", "-Wall", "-Wextra"]
            if os.name == "nt":
                flags_fb.append("-static")
            flags_fb += [str(cpp_src), "-o", str(exe)]
            comp = subprocess.run(flags_fb, capture_output=True, text=True)
            assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"

        # Build tiny synthetic GeoSphere-k2 model and export FP32 + Q4_0-LS + Q2_LS
        torch.manual_seed(7)
        m = geospin.GeoSphereDelta(256, n_groups=32, k_factor=2, n_heads=4, d_sphere=8, n_layers=2, ff_expand=1.5)
        ckpt = tmp / "tiny.pt"
        torch.save(m.state_dict(), ckpt)
        cwd_old = os.getcwd()
        try:
            os.chdir(tmp)
            export_geosphere_v2(
                ckpt_path=str(ckpt),
                prefix="tiny",
                n_groups=32,
                k_factor=2,
                n_heads=4,
                n_layers=2,
                d_sphere=8,
                ff_expand=1.5,
                prompt_bytes=b"hello geodesic world! 0123456789",
                skip_fp32=False,
            )
            for bin_name, ref_name in (
                ("tiny_fp32.bin", "tiny_ref.bin"),
                ("tiny_q4ls.bin", "tiny_q4ref.bin"),
                ("tiny_q2ls.bin", "tiny_q2ref.bin"),
                ("tiny_q158ls.bin", "tiny_q158ref.bin"),
            ):
                p = subprocess.run(
                    [str(exe), bin_name, ref_name, "--fp32-act", "--threads", "2", "--bench", "0"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                m_err = re.search(r"max_err=([0-9.eE+-]+)", p.stdout)
                m_top = re.search(r"top1=(\d+)/(\d+)", p.stdout)
                assert m_err and m_top, f"Unexpected parity output for {bin_name}:\n{p.stdout}"
                err = float(m_err.group(1))
                assert err < 1e-4, f"{bin_name} parity error too high: {err}"
                assert m_top.group(1) == m_top.group(2), f"{bin_name} top1 mismatch: {m_top.group(0)}"

            # BRN3 split continuity test under live online adaptation (--online-lr 0.08)
            full_text = "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"
            p1_text = full_text[:24]
            p2_text = full_text[24:]
            r_full = subprocess.run(
                [str(exe), "tiny_q4ls.bin", "--threads", "2", "--online-lr", "0.08", "--bench", "0", "--ingest-text", full_text],
                capture_output=True, text=True, check=True,
            )
            subprocess.run(
                [str(exe), "tiny_q4ls.bin", "--threads", "2", "--online-lr", "0.08", "--bench", "0", "--ingest-text", p1_text, "--save-brain", "split.brain"],
                capture_output=True, text=True, check=True,
            )
            r_split = subprocess.run(
                [str(exe), "tiny_q4ls.bin", "--threads", "2", "--online-lr", "0.08", "--bench", "0", "--load-brain", "split.brain", "--ingest-text", p2_text],
                capture_output=True, text=True, check=True,
            )
            l_full = re.findall(r"last_logit\d+=([0-9.eE+-]+)", r_full.stdout)
            l_split = re.findall(r"last_logit\d+=([0-9.eE+-]+)", r_split.stdout)
            assert l_full and l_full == l_split, f"BRN3 split mismatch: full={l_full} vs split={l_split}"

            # Build tiny synthetic TrueDense-k1 (TDK1) model and export FP32 + Q4_0-LS + Q2_LS
            torch.manual_seed(11)
            td = CleanKroneckerDeltaNet(256, n_groups=32, k_factor=1, n_heads=4, n_layers=2, ff_expand=1.5, use_lag1=True, silu_conv=False, chunk_size=32)
            td_ckpt = tmp / "td_tiny.pt"
            torch.save(td.state_dict(), td_ckpt)
            export_truedense_v2(
                ckpt_path=str(td_ckpt),
                prefix="td_tiny",
                n_groups=32,
                n_heads=4,
                n_layers=2,
                ff_expand=1.5,
                prompt_bytes=b"hello truedense world! 0123456789",
                skip_fp32=False,
            )
            for bin_name, ref_name in (
                ("td_tiny_fp32.bin", "td_tiny_ref.bin"),
                ("td_tiny_q4ls.bin", "td_tiny_q4ref.bin"),
                ("td_tiny_q2ls.bin", "td_tiny_q2ref.bin"),
                ("td_tiny_q158ls.bin", "td_tiny_q158ref.bin"),
            ):
                p = subprocess.run(
                    [str(exe), bin_name, ref_name, "--fp32-act", "--threads", "2", "--bench", "0"],
                    capture_output=True, text=True, check=True,
                )
                m_err = re.search(r"max_err=([0-9.eE+-]+)", p.stdout)
                m_top = re.search(r"top1=(\d+)/(\d+)", p.stdout)
                assert m_err and m_top, f"Unexpected TDK1 parity output for {bin_name}:\n{p.stdout}"
                err = float(m_err.group(1))
                assert err < 1e-4, f"{bin_name} TDK1 parity error too high: {err}"
                assert m_top.group(1) == m_top.group(2), f"{bin_name} TDK1 top1 mismatch: {m_top.group(0)}"

            # Shannon entropy noise gate test (--noise-gate-bpb 5.5)
            ascii_prose = (b"Once upon a time, a little girl named Lily walked to the quiet park. " * 20)[:1024]
            noise_bytes = random.Random(0).randbytes(1024)
            (tmp / "clean.bin").write_bytes(ascii_prose)
            (tmp / "noise.bin").write_bytes(noise_bytes)
            r_clean = subprocess.run(
                [str(exe), "td_tiny_q4ls.bin", "--threads", "2", "--bench", "0", "--online-lr", "0.08", "--noise-gate-bpb", "5.5", "--eval-bpb", "clean.bin", "1023"],
                capture_output=True, text=True, check=True,
            )
            r_noise = subprocess.run(
                [str(exe), "td_tiny_q4ls.bin", "--threads", "2", "--bench", "0", "--online-lr", "0.08", "--noise-gate-bpb", "5.5", "--eval-bpb", "noise.bin", "1023"],
                capture_output=True, text=True, check=True,
            )
            mc = re.search(r"noise_skipped=(\d+)", r_clean.stdout)
            mn = re.search(r"noise_skipped=(\d+)", r_noise.stdout)
            assert mc and mn, f"Missing noise_skipped in output:\n{r_clean.stdout}\n{r_noise.stdout}"
            assert int(mc.group(1)) == 0, f"Expected 0 false sheds on ASCII prose, got {mc.group(1)}"
            assert int(mn.group(1)) > 900, f"Expected >900 skipped noise bytes, got {mn.group(1)}"
        finally:
            os.chdir(cwd_old)


def main() -> int:
    tests = [
        ("test_core_self_checks", test_core_self_checks),
        ("test_short_sequence_boundaries", test_short_sequence_boundaries),
        ("test_gpu_watchdog_logic", test_gpu_watchdog_logic),
        ("test_cpp_engine_parity_and_brn3_continuity", test_cpp_engine_parity_and_brn3_continuity),
    ]
    for name, fn in tests:
        print(f"RUN {name} ...", flush=True)
        fn()
        print(f"PASS {name}", flush=True)
    print("\nALL INVARIANT & PARITY TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
