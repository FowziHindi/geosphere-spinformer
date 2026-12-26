"""Phase 5 Pillar 5.3A Benchmark: Anchor-Once Equilibrium-LM (O(1)-VRAM Test-Time Scaling).

Parts:
  - 5.3A.1: O(1) backward VRAM proof across K in {2, 4, 8, 16, 32} at 8.2M scale.
  - 5.3A.2: Matched ~8.2M TinyStoriesV2 LM (Muon 0.003, 1,200 steps, seed=42):
      - EquilibriumLM-8.2M+Muon (4 front TrueDense-k1 + 1 Anchor-Once EqCore, K_train in {1..4})
      - Control B: TrueDense-k1-8L-8.2M+Muon (8 static layers at d_model=320, ~8.2M params)
      - Control A reference: TrueDense-k1-6L-8.2M+Muon (Phase 4 3-seed 4x=1.0440 +- 0.0009)
      Evaluates EquilibriumLM across K in {1, 2, 4, 8, 16} (fixed-K AND per-token halted).
  - 5.3A.3: Quick zero-CoT multi-hop probe (~85K EquilibriumLM vs TrueDense-k1 on 2-hop / 3-hop chains).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import deltaspin
from bench import DEVICE, eval_bpb, set_seed
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from bench_v10_track4a import sample_multihop_chain_batch
from equilibrium_lm import EquilibriumLM
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def measure_o1_vram() -> dict:
    print("\n=== Pillar 5.3A Part 1: 8.2M O(1) Backward VRAM Check (K=2..32) ===", flush=True)
    res = {}
    for kv in (2, 4, 8, 16, 32):
        m = EquilibriumLM(
            256, d_model=384, n_heads=8, n_front=4, ff_expand=1.95, chunk_size=64,
            k_max=kv, k_diff_tail=2, n_bwd_neumann=3, bwd_damping=0.5, eps_halt=0.0,
            stochastic_k=False, fp_loss_weight=0.05,
        ).to(DEVICE)
        m.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randint(0, 256, (8, 256), device=DEVICE)
        lg, eq = m(x, n_loops=kv)
        (lg.pow(2).mean() + eq).backward()
        mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
        res[f"K={kv}_mb"] = mb
        print(f"  K={kv:2d} | peak_vram={mb:.2f} MB", flush=True)
        del m, x, lg, eq
        torch.cuda.empty_cache()
    res["delta_K32_vs_K2_mb"] = round(abs(res["K=32_mb"] - res["K=2_mb"]), 2)
    return res


def run_8m_eq_lm(steps: int = 1200, seed: int = 42) -> dict:
    print("\n=== Pillar 5.3A Part 2: Matched 8.2M Equilibrium-LM vs 8L Static Control ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    # 1. Control B: depth-matched 8-layer static TrueDense-k1 (~8.2M)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    set_seed(seed)
    ctrl8 = CleanKroneckerDeltaNet(V, 320, 1, 8, n_layers=8, ff_expand=1.60, chunk_size=64).to(DEVICE)
    p_ctrl8 = count_params(ctrl8)
    opt_c = MuonAdamW(ctrl8, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=steps)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ctrl8.train()
    for step in range(steps):
        opt_c.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = ctrl8(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / grad_accum
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(ctrl8.parameters(), 1.0)
        opt_c.step()
        sched_c.step()
        if (step + 1) % 300 == 0:
            print(f"    [TrueDense-8L] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el_c = time.perf_counter() - t0
    vram_c = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    m_c = evaluate_full(ctrl8, va_data, T1=T1, T4=T4, T8=T8)
    print(
        f"  TrueDense-8L  | {p_ctrl8/1e6:.3f}M | VRAM={vram_c:.2f}GB | 1x={m_c['bpb_1x_256']:.4f} | "
        f"4x={m_c['bpb_4x_1024']:.4f} | 8x={m_c['bpb_8x_2048']:.4f} | Q4={m_c['q4_4x']:.4f} | Q2={m_c['q2_4x']:.4f} ({el_c:.1f}s)",
        flush=True,
    )
    del ctrl8, opt_c, sched_c
    torch.cuda.empty_cache()

    # 2. EquilibriumLM-8.2M (4 front + 1 Anchor-Once EqCore, K_train in {1..4})
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    set_seed(seed)
    eqm = EquilibriumLM(
        V, d_model=384, n_heads=8, n_front=4, ff_expand=1.95, chunk_size=64,
        k_max=4, k_diff_tail=2, n_bwd_neumann=3, bwd_damping=0.5, eps_halt=0.03,
        stochastic_k=True, fp_loss_weight=0.05,
    ).to(DEVICE)
    p_eq = count_params(eqm)
    opt_e = MuonAdamW(eqm, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=steps)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    eqm.train()
    for step in range(steps):
        opt_e.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, eq_loss = eqm(xb)
                loss = (F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) + eq_loss) / grad_accum
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(eqm.parameters(), 1.0)
        opt_e.step()
        sched_e.step()
        if (step + 1) % 300 == 0:
            print(f"    [EquilibriumLM] step {step+1}/{steps} loss={loss_sum:.4f} res={eqm.last_residual:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el_e = time.perf_counter() - t0
    vram_e = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    eqm.eval()
    k_sweep_fixed = {}
    k_sweep_halt = {}
    for kv in (1, 2, 4, 8, 16):
        eqm.eq_core.k_max = kv
        eqm.eq_core.eps_halt = 0.0
        b4_f = round(eval_bpb(eqm, va_data, T4, n_batches=12, batch_size=4), 4)
        k_sweep_fixed[f"K={kv}"] = b4_f
        eqm.eq_core.eps_halt = 0.03
        b4_h = round(eval_bpb(eqm, va_data, T4, n_batches=12, batch_size=4), 4)
        k_sweep_halt[f"K={kv}"] = {"bpb_4x": b4_h, "mean_steps": round(eqm.last_halt_steps, 2)}
        print(f"    [EqLM K={kv:2d}] fixed_4x={b4_f:.4f} | halted_4x={b4_h:.4f} (avg_steps={eqm.last_halt_steps:.2f})", flush=True)

    eqm.eq_core.k_max = 4
    eqm.eq_core.eps_halt = 0.0
    m_e = evaluate_full(eqm, va_data, T1=T1, T4=T4, T8=T8)
    print(
        f"  EquilibriumLM | {p_eq/1e6:.3f}M | VRAM={vram_e:.2f}GB | 1x={m_e['bpb_1x_256']:.4f} | "
        f"4x={m_e['bpb_4x_1024']:.4f} | 8x={m_e['bpb_8x_2048']:.4f} | Q4={m_e['q4_4x']:.4f} | Q2={m_e['q2_4x']:.4f} ({el_e:.1f}s)",
        flush=True,
    )
    del eqm, opt_e, sched_e
    torch.cuda.empty_cache()

    return {
        "TrueDense-8L-8.2M+Muon": {"params": p_ctrl8, "sec": round(el_c, 1), "peak_vram_gb": vram_c, **m_c},
        "EquilibriumLM-8.2M+Muon": {
            "params": p_eq, "sec": round(el_e, 1), "peak_vram_gb": vram_e, **m_e,
            "k_sweep_fixed_4x": k_sweep_fixed, "k_sweep_halted_4x": k_sweep_halt,
        },
    }


def run_multihop_probe(steps: int = 2000, seed: int = 42) -> dict:
    print("\n=== Pillar 5.3A Part 3: Zero-CoT Multi-Hop Probe (~85K EqLM vs TrueDense-k1) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    n_ent = 40
    V = n_ent + 2
    specs = [
        ("TrueDense-k1(3L)", lambda: CleanKroneckerDeltaNet(V, 48, 1, 8, n_layers=3, ff_expand=1.95, chunk_size=32)),
        ("EquilibriumLM(2f+Eq)", lambda: EquilibriumLM(V, d_model=48, n_heads=8, n_front=2, ff_expand=1.95, chunk_size=32, k_max=8, k_diff_tail=2, eps_halt=0.03, stochastic_k=True, fp_loss_weight=0.05)),
    ]
    out = {}
    for name, ctor in specs:
        set_seed(seed)
        m = ctor().to(DEVICE)
        np = count_params(m)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)
        t0 = time.perf_counter()
        m.train()
        for step in range(steps):
            xs, ys, msk = sample_multihop_chain_batch(48, 6, (1, 2, 3), n_ent, g)
            xs, ys, msk = xs.to(DEVICE), ys.to(DEVICE), msk.to(DEVICE)
            lg, eq = m(xs)
            loss = F.cross_entropy(lg[msk], ys[msk]) + (eq if isinstance(eq, torch.Tensor) else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 1000 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        el = time.perf_counter() - t0
        m.eval()
        probe = {}
        for pname, nch, hops in [("2hop_1x_6ch", 6, (2,)), ("3hop_1x_6ch", 6, (3,))]:
            gg = torch.Generator().manual_seed(9000 + nch + hops[0] * 10)
            corr, tot = 0, 0
            with torch.no_grad():
                for _ in range(10):
                    xs, ys, msk = sample_multihop_chain_batch(48, nch, hops, n_ent, gg)
                    xs, ys, msk = xs.to(DEVICE), ys.to(DEVICE), msk.to(DEVICE)
                    lg, _ = m(xs, n_loops=8) if "EquilibriumLM" in name else m(xs)
                    corr += (lg[msk].argmax(-1) == ys[msk]).sum().item()
                    tot += msk.sum().item()
            probe[pname] = round(100.0 * corr / tot, 2)
        out[name] = {"params": np, "sec": round(el, 1), **probe}
        print(f"  {name:22s} | {np:6d}p | 2hop={probe['2hop_1x_6ch']:5.1f}% | 3hop={probe['3hop_1x_6ch']:5.1f}% ({el:.1f}s)", flush=True)
        del m, opt, sched
        torch.cuda.empty_cache()
    return out


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    vram = measure_o1_vram()
    lm = run_8m_eq_lm()
    mh = run_multihop_probe()

    eq_m = lm["EquilibriumLM-8.2M+Muon"]
    ks = eq_m["k_sweep_fixed_4x"]
    drop_k1_k4 = round(ks["K=4"] - ks["K=1"], 4)
    drift_k4_k16 = round(ks["K=16"] - ks["K=4"], 4)
    gates = {
        "o1_vram_flat_lt_2mb": vram["delta_K32_vs_K2_mb"] < 2.0,
        "test_time_drop_k1_to_k4": drop_k1_k4,
        "monotonic_drop_le_neg0015": drop_k1_k4 <= -0.015,
        "drift_k4_to_k16": drift_k4_k16,
        "drift_k16_le_0005": drift_k4_k16 <= 0.005,
        "eq_4x_le_1.025": eq_m["bpb_4x_1024"] <= 1.025,
    }
    out = {"o1_vram_check": vram, "lm_8m": lm, "multihop_probe": mh, "kill_gates": gates}
    Path("results/results_v11_pillar53_eq_lm.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v11_pillar53_eq_lm.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
