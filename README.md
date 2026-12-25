# GeoSphere-Spinformer

Reproducible experiments on norm-free hyperspherical sequence models (`GeoSphereDelta`), oblique-sphere fast-weight memory (`Riemannian-TTT`), non-Abelian Cayley state transitions (`Loxo-Cayley`), implicit `O(1)`-VRAM geodesic equilibrium (`GeoDEQ`), and a bare-metal C++20 AVX2 streaming engine with persistent online readout adaptation (`geosphere_stream_v2`). Every benchmark, confound audit, negative result, and raw JSON log in this repository ran on a single consumer laptop (`NVIDIA GeForce RTX 4050 Laptop GPU 6 GB VRAM`, `Intel i7-12650H`, `15.69 GB RAM`).

## Verified Results Summary (`results/*.json`)

| Track | Model / Binary | Key Metric (Exact Raw Log) | Matched Control | Honest Limit / Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Pillar 1 (AdamW `8.3M`)** | `GeoSphere-k2-8.3M(S^21)` (0-Norm, 0-RoPE) | `1x=1.1230 \| 4x=1.0925 \| 8x=1.0831` (`S_act=4.31`) | `TrueDense-k1` `4x=1.1540`, `Kronecker-k2` `1.1445`, `StandardGPT` `3.4744` | Retracted as a general win over `RMSNorm` once `Muon` is enabled (see below). |
| **Pillar 1 (`Muon 8.3M`)** | `GeoSphere-k2-8.3M+Muon(0.003)` | `1x=1.0737 \| 4x=1.0370 \| 8x=1.0308` (`Q4=1.0831`, `S_act=4.32`) | `TrueDense-k1+Muon(0.003)`: `1x=1.0719 \| 4x=1.0437 \| 8x=1.0298` (`1.77x` faster) | `Muon` closes the AdamW conditioning gap and worsens post-training `Q2_LS` across all architectures. |
| **Pillar 1 (`12L–18L`)** | `18L_GeoSphere-k2(0-Norm)` (`2.51M`) | `4x=1.1927 \| 8x=1.1927 \| S_act=3.47` | `18L_Kronecker(RMSNorm)`: `1.2235`, `NoNorm`: `1.2307` (`S_act=12.19`) | Tested under AdamW (`lr=3e-3`), single seed `42`. |
| **Pillar 2 (`Riemannian-TTT`)** | `Riemannian-TTT(2xSwiGLU)` (`82.0K`p) | `1M` tok `norm_err=1.19e-07`; Overwrite MQAR `4x=79.3% \| 8x=41.2%` | `GeoSphere-k2`: `45.5% \| 20.3%`; `Kronecker-k3`: `50.7% \| 24.0%` | `12.6x` slower in eager PyTorch; isolated `64K` OOD live gain is `-0.0738 bpb` (not `-1.02`). |
| **Pillar 3A (`A_5` 60-State)** | `Unitary-2xRank2Loxo-SO5` (`53.3K`p, `0` curriculum) | `1x=100.0% \| 2x=100.0% \| 4x=99.85% \| 8x=96.35%` | `GRU(128)`: `31.5% / 3.0%`; linear `GeoSphere`: `13.7% / 1.9%` | Collapses under post-training 4-bit PTQ (`3.07%` at `4x`); needed `6,000` steps and locked `beta=1`. |
| **Pillar 3B (`GeoDEQ` 2-Hop)** | `GeoDEQ(tail=2, Neumann3, K6)` (`55.4K`p) | `O(1)` VRAM (`113.13 MB` `K=4..64`); `1x=99.61% \| 2x=79.62% \| Q4=74.18%` | `GeoSphere(3L)`: `21.0% / 13.5%`; `LoopedGPT`: `21.1% / 13.8%` | Accuracy drops beyond training depth `K=6` (`25.4%` at `K=32/64` with leaf halting). |
| **Pillar 4 (`GeoPatch`)** | `GeoPatch-Byte2Concept-3.0M` | `4x=2.4777` (`2.52 B/concept`, `472.0s`) | `PureByte-GeoSphere-3.0M`: `2.4017`, `StandardGPT-BPE(T=256)`: `2.3927` | **Failed kill-gate — excluded from Pillar 5.** |
| **Pillar 5 (`28.8M` Mixed)** | `TrueDense-k1-28.7M+Muon` / `LivingMem-28.8M` | `4x=2.2545 / 2.2818`; `8x=2.4313 / 2.4634`; `En Q4=1.2222 / 1.2523` | `StandardGPT-SwiGLU-28.8M+Muon`: `4x=2.3427 \| 8x=2.5593 \| En Q4=1.3583` | Single seed `42`; under `Muon`, `TrueDense-k1` beats `GeoSphere-k2` on accuracy, speed (`1.57x`), and VRAM (`1.98x`). |
| **Pillar 5 (C++20 CPU v2.1/v3)** | `geosphere_stream_v2` (`0 MB` VRAM, `6T`) | `TDK1 8.2M Q4×Q8` (`4.75 MiB`, `422.6 KiB` state): **`3,453 B/s`**, `16K=0.9709 bpb`; `GSP8 8.3M`: `2,143 B/s`; `28.8M`: `684–720 B/s` | Parity `max_err <= 1.81e-05` (`100%` top-1); `BRN3` split `0.000000`; noise gate `5.5` sheds `99.71%` noise (`0%` false shed) | `120K` Py->C++->En->Py live `--online-lr 0.08`: `2.2663 -> 1.9417 bpb` (`-0.3246`). |
| **Phase 4A (`GeoDEQ` Contractive)** | `GeoDEQ-Contractive(1..3h)` (`27.0K`p) | `O(1)` VRAM (`138.55 MB` `K=4..64`); `2hop_1x` `K8->K64`: `75.73% -> 75.56%`; `3hop_1x`: `8.06% -> 32.33%` | `GeoSphere(3L)` (`80.6K`p): `16.91% / 16.35%`; unhalted `K=64`: `39.31% / 19.58%` | Unseen `4hop_6ch` peaks at `18.99%`; `A_5 QAT4` failed to reproduce Phase 3's `100.0%` run (see below). |
| **Phase 4B (`Q2_LS` `Muon` QAT)** | `TrueDense-k1` / `GeoSphere-k2` `8.3M` Q2-QAT | `Q2=1.1307 (-0.0063)` / `1.1447 (-0.0269)` vs. FP32 master; CPU `16K`: `1.0256 / 1.0054 bpb` in `2.72–2.80 MiB` | PTQ `Q2`: `1.3218 / 1.3984` (`-0.1911..-0.2537 bpb` recovered) | Both sit `0.011–0.025` above the `1.12` target; `Q2` QAT adds `~37%` train time. |
| **Phase 4C.1 (`Hybrid TTT`)** | `Hybrid-5TD+1TTT-8M` (`8.15M`p) | `Q4=1.0753`, `Q2=1.3122` (lowest `8.3M` Muon PTQ); `ID64K` live `-0.0431 bpb` | `TrueDense-k1(3L)` MQAR: `92.40% / 35.62%` vs. `Hybrid-2TD+1TTT`: `14.17% / 5.60%` | `Hybrid-5TD+1TTT` regressed `+0.0571 bpb` live on `OOD64K` (`4.5564` vs. `4.4993`) and ran `846.8s`. |
| **Phase 4D (3-Seed `8.3M` `Muon`)** | `TrueDense-k1` vs. `GeoSphere-k2` (`s=42,137,2026`) | `4x`: `1.0440±0.0009` vs. `1.0414±0.0042`; `Q2`: **`1.3207±0.0110`** vs. `1.4099±0.0168` | `S_act`: **`4.2933±0.0306`** (`GeoSphere`) vs. `5.7300±0.1929` (`TrueDense`) | Tied on `1x/4x/8x/Q4`; `TrueDense` wins `Q3/Q2/Q1.58` PTQ, `GeoSphere` wins `S_act` variance (`6.3x`). |

### Matched `28.8M` Mixed-Domain Table (`results/results_v9_pillar5.json`)

Corpus: `11.99 MB` train / `0.75 MB` strictly file/story-separated validation (`1/3` `TinyStoriesV2` English, `1/3` Python stdlib `.py`, `1/3` C/C++ headers). Optimizer: `MuonAdamW(lr_muon=0.0025, lr_adamw=1.5e-3)`, `1,000` steps, `eff_batch=16`, hybrid `bf16` WY, `seed=42`, `0 MiB` hash.

| Model | Params | Peak VRAM | Train s | Macro `1x` | Macro `4x` | Macro `8x` | `4x` (`En / Py / C++`) | `En` `Q4 / Q3 / Q2` | `En` `1x->8x` | `S_act / S_w` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TrueDense-k1-28.7M+Muon`** (RMSNorm) | `28,723,392` | `1.81 GB` | `388.2` | **`2.2813`** | **`2.2545`** | **`2.4313`** | **`1.1681 / 2.1781 / 3.4172`** | **`1.2222 / 1.2616 / 1.4492`** | `-0.0320` | `6.26 / 4.87` |
| `LivingMem-28.8M` (`GeoSphere-k2+Muon`, 0-Norm) | `28,790,560` | `3.58 GB` | `609.1` | `2.3169` | `2.2818` | `2.4634` | `1.2002 / 2.2211 / 3.4241` | `1.2523 / 1.3217 / 1.6480` | **`-0.0411`** | **`4.71 / 4.74`** |
| `StandardGPT-SwiGLU-28.8M+Muon` (RoPE) | `28,805,200` | **`1.26 GB`** | **`161.6`** | `2.3338` | `2.3427` | `2.5593` | `1.2844 / 2.3118 / 3.4320` | `1.3583 / 1.4961 / 1.8725` | `+0.1465` | `6.62 / 5.49` |

## Caught Confounds & Falsified Hypotheses

Recording dead ends and caught bugs alongside verified gains prevents overfitting conclusions to weak baselines:

- **Phase 4A.1 `A_5` Seed/Hyperparameter Reproducibility Gap:** Re-running `Unitary-2xRank2Loxo-SO5` (`53,320p`, `seed=42`, `6,000` FP32 warmup steps before `QAT4`) stayed at `1x=11.85%` (`Q4_4x=1.62%`), with zero math diff in `loxo_cayley.py` vs. `v0.1.0`. The earlier Phase 3 `100.0%` run is sensitive to uncaptured run state and remains an open reproducibility item.
- **Phase 4C.1 Mixed `TrueDense + TTT` Tradeoff:** `Hybrid-2TD+1TTT` (`89.1K`p) stalled on Overwrite MQAR (`1x=14.17%`, `4x=5.60%` vs. `TrueDense-k1(3L)` `92.40% / 35.62%`), and `Hybrid-5TD+1TTT-8M` regressed `+0.0571 bpb` live on `OOD64K` (`4.5564` vs. `4.4993`) despite beating all `8.3M` Muon baselines on PTQ `Q4/Q2`.
- **Dual-Manifold (`GeoSphere × Muon`) vs. `TrueDense-k1 + Muon`:** `GeoSphere-k2` led decisively under AdamW (`1.15M` 3-seed sweep, `8.3M` LR audit, and `12L–18L`). Adding matched `Muon` updates to Euclidean RMSNorm `TrueDense-k1` closed the accuracy gap (`v0.2.0` 3-seed `8.3M`: tied on `1x/4x/8x/Q4`; `TrueDense-k1` leads `Q3/Q2/Q1.58` PTQ and CPU speed/state, while `GeoSphere-k2` holds `6.3x` tighter `S_act` variance). At `28.8M`, `TrueDense-k1+Muon` beat `GeoSphere-k2+Muon` across accuracy, speed (`1.57x`), and VRAM (`1.98x`).
- **`Muon` Post-Training 2-Bit / Ternary Regression:** Orthogonalized `Muon` updates spread weight energy across singular directions and increased post-training `Q2_LS` / `Q1.58_LS` degradation across every tested architecture (`GeoSphere-8.3M` `Q2 Δ: +0.211 -> +0.361`). QAT is required for sub-3-bit deployment.
- **Pillar 4 (`GeoPatch`) Dynamic Patching Failure:** Even with causal z-scored tension routing and STE ratio control (`2.52 B/concept`), `GeoPatch-3.0M` trailed `PureByte-GeoSphere-3.0M` by `+0.076 bpb` across `1x/4x/8x` and ran `3.4x` slower at matched `~70 TFLOPs`.
- **Pillar 2 `64K` Drift Separation:** Raw `first4K -> last16K` loss fell `-1.0208 bpb` on the unseen `64K` prose stream, yet a frozen-fast-weight ablation dropped `-0.9950 bpb` on the exact same bytes. Window-by-window comparison isolates the true online adaptation gain at `-0.0738 bpb` overall (`-0.5558 bpb` in-domain).
- **Earlier `v7` Confound & VRAM Fixes (`results/results_v7_audit.json`):** Giving `k=1` the same `w_lag1` bigram matrix and residual conv as Kronecker/GeoSpin flipped `177K` Byte-LM back to `k=1` (`1.7278 +- 0.0047`). Removing an accidental autograd retention bug fixed `5x–10x` inflated `2K` VRAM readings.
- **Failed Earlier Variants:** Weight tying (`tok_emb = head`) degraded all three architectures in tiny fp32 byte LMs (`results/results_v2.json`). Quaternion `S^3` (`SU2SpinorV4`) and Bloch-ball `B^3` (`BlochLLB-Free`) trailed `GeoSphere-Delta` on Byte-LM despite exact `K=64` convergence. Early MQAR sampling with replacement allowed `Copy Radar` to score `~23%` via repeated queries; all final MQAR numbers use strict without-replacement queries.

## Quickstart & Repository Layout

```text
src/         Core PyTorch modules (geospin, deltaspin, muon_opt, riemannian_ttt, loxo_cayley, geodeq, geopatch, hybrid_ttt, export_geosphere_v2)
benchmarks/  Experiment drivers covering v1–v10 (including matched 28.8M controls & Phase 4 tracks)
cpp/         Bare-metal C++20 v3 engine (geosphere_stream_v2.cpp: GSP8 + TDK1 + BRN3 + --noise-gate-bpb)
tools/       gpu_watchdog.py (thermal/RAM/AC monitor) & download_data.py (TinyStoriesV2 fetcher)
tests/       test_invariants.py (math self-checks, T=0..3 bounds, watchdog, GSP8/TDK1 C++ parity, BRN3 & noise gate)
results/     Raw committed JSON logs for every reported table (v1–v10)
```

1. **Install dependencies & run the 1-minute CPU smoke suite** (verifies all 9 module `self_check()` suites, `T=0..3` boundaries, watchdog logic, and compiles + parity-tests `cpp/geosphere_stream_v2.cpp` across `GSP8`/`TDK1` FP32/`Q4_0-LS`/`Q2_LS`, `BRN3` split continuity, and `--noise-gate-bpb 5.5`):
   ```bash
   pip install -r requirements.txt
   python reproduce.py --smoke
   ```
2. **Download `TinyStoriesV2-GPT4-valid.txt` (`~22.5 MB`, ignored by git) & list reproduce commands:**
   ```bash
   python tools/download_data.py
   python reproduce.py --list
   ```
3. **Monitor laptop GPU/RAM/AC health during long runs (pure stdlib):**
   ```bash
   python tools/gpu_watchdog.py --once
   python tools/gpu_watchdog.py --interval 15 --max-temp 82 --min-free-ram-gb 1.5 --require-ac --log watchdog.jsonl --pause-file .gpu_pause
   ```
4. **Build and run the standalone C++20 v3 engine (`0 MB` VRAM, supports both `GSP8` and `TDK1` binaries):**
   ```bash
   make -C cpp
   ./cpp/geosphere_stream_v2 model_q4ls.bin --threads 6 --online-lr 0.08 --noise-gate-bpb 5.5 --eval-bpb val.bin 16383 --save-brain session.brain
   ./cpp/geosphere_stream_v2 model_q4ls.bin --threads 6 --online-lr 0.08 --noise-gate-bpb 5.5 --load-brain session.brain --gen "def parse(" 180 0.7 0.9
   ```
   Binary checkpoints (`.pt`, `.bin`, `.brain`) and raw datasets (`data/`) are intentionally excluded from git history and can be regenerated via the scripts in `benchmarks/` or attached to GitHub Releases.

## Acknowledgments & Attribution

- **Initial inspiration & X community hints:** This investigation started from Dec 2026 posts by `@cirnosad` describing zero-Norm/zero-RoPE `SU(2)` LLG spinor dynamics, a 3-tier neural + episodic copy-radar + sparse-hash split (`CarbonBrain`), and L2-resident C++/AVX2 inference. `@Revedelune9` highlighted separated sub-block-32 `Q4_0` quantization with Gauss-Markov optimal least-squares scales (`s*_LS = <x, q> / ||q||^2`). `@WissBuilds` and `@misskhan` published related probes and architectural notes that informed several control experiments.
- **Peer-reviewed ML & geometry lineage:** Hyperspherical normalization connects directly to `nGPT` (Loshchilov et al., arXiv:2410.01131); Householder rank-1 linear attention builds on `DeltaNet` / `Gated DeltaNet` (Yang et al., 2024); spectral orthogonalized optimization uses `Muon` (Jordan et al., 2024); fast-weight inner-loop memory builds on `TTT` (Sun et al., 2024) and `Titans` (Behrouz et al., 2024); implicit fixed-point differentiation builds on `DEQ` (Bai et al., 2019).
- **Independent work in this repository:** `@cirnosad` published no public code or model weights. All code in this repository, the confound audits (`v7` `w_lag1`/VRAM fixes, Pillar 1 `Muon` audit, Pillar 2 drift separation, `28.8M` matched controls), the `GeoSphere-Delta` / `Riemannian-TTT` / `Unitary-2xRank2Loxo-SO5` / `GeoDEQ` implementations, `tools/gpu_watchdog.py`, and the standalone `geosphere_stream_v2.cpp` AVX2 engine were written, debugged, and empirically measured independently.

## License & Citation

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`). See [CITATION.cff](CITATION.cff) for BibTeX metadata.
