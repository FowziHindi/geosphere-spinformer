"""Phase 5 Pillar 5.1 Benchmark: Unified Cartan-DeltaNet (A_5 + Overwrite MQAR + 8.2M Muon LM).

Parts:
  - 5.1A: 60-state non-solvable A_5 (3 seeds: 42, 137, 2026, ZERO curriculum, 6,000 steps).
          Tests CartanUnitary-r2-SO3, CartanUnitary-r2-SO5, CartanUnitary-r4-SO5, plus general
          CartanDeltaNet-2L vs TrueDense-k1(2L). Runs 2,500-step STE Q4_0-LS QAT on best grokked model.
  - 5.1B: Extreme 4x-8x Dynamic Overwrite MQAR (without replacement, matched ~86K params, 1,600 steps).
          Compares r=1/r=2 x chi0=False/True (reference: Pillar 2 Riemannian-TTT 79.3% / 41.2%).
  - 5.1C: 8.2M TinyStoriesV2 LM under matched Muon(0.003, a1.5e-3) (1,200 steps, seed=42, Triton WY).
          Compares TrueDense-k1(r=1, chi0=0), TrueDense-k1+chi0(r=1, chi0), and Cartan-DeltaNet(r=2, chi0).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import deltaspin
from bench import DEVICE, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from bench_v9_pillar3 import sample_a5_batch
from cartan_delta import CartanDeltaNet, CartanUnitaryTracker
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _eval_a5(model, L: int, st: int) -> float:
    model.eval()
    gg = torch.Generator().manual_seed(5000 + L)
    corr, tot = 0, 0
    with torch.no_grad():
        for _ in range(12):
            xs, ys = sample_a5_batch(64, L, gg)
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            lg, _ = model(xs)
            corr += (lg[:, st:].argmax(-1) == ys[:, st:]).sum().item()
            tot += ys[:, st:].numel()
    return 100.0 * corr / tot


def run_part51a_a5() -> dict:
    print("\n=== Pillar 5.1 Part A: 60-State Non-Solvable A_5 (3 Seeds, ZERO Curriculum) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    V = 60
    specs = [
        ("CartanUnitary-r2-SO3", lambda: CartanUnitaryTracker(V, n_heads=6, d_rot=3, r_reflections=2, d_hid=160), 6000, (42, 137, 2026)),
        ("CartanUnitary-r2-SO5", lambda: CartanUnitaryTracker(V, n_heads=4, d_rot=5, r_reflections=2, d_hid=160), 6000, (42, 137, 2026)),
        ("CartanUnitary-r4-SO5", lambda: CartanUnitaryTracker(V, n_heads=4, d_rot=5, r_reflections=4, d_hid=152), 6000, (42, 137, 2026)),
        ("TrueDense-k1-2L(free)", lambda: CartanDeltaNet(V, d_model=80, n_heads=4, n_layers=2, r_reflections=1, ff_expand=1.6, chunk_size=16, use_chi0=False), 2000, (42,)),
        ("CartanDelta-r2-2L(free)", lambda: CartanDeltaNet(V, d_model=64, n_heads=4, n_layers=2, r_reflections=2, ff_expand=1.4, chunk_size=16, use_chi0=True), 2000, (42,)),
    ]

    results = {}
    best_unitary = None  # (acc_4x, name, ctor, seed)

    for name, ctor, steps, seeds in specs:
        runs = []
        for seed in seeds:
            wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
            set_seed(seed)
            model = ctor().to(DEVICE)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            g = torch.Generator().manual_seed(seed)

            t0 = time.perf_counter()
            model.train()
            last_loss = 0.0
            for step in range(steps):
                xs, ys = sample_a5_batch(64, 16, g)
                xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                lg, _ = model(xs)
                loss = F.cross_entropy(lg.reshape(-1, V), ys.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = loss.item()
                if (step + 1) % 2000 == 0:
                    print(f"    [{name} s={seed}] step {step+1}/{steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            el = time.perf_counter() - t0
            a1 = round(_eval_a5(model, 16, 0), 2)
            a2 = round(_eval_a5(model, 32, 16), 2)
            a4 = round(_eval_a5(model, 64, 32), 2)
            a8 = round(_eval_a5(model, 128, 64), 2)
            aq4 = round(eval_q4_0_ls(model, lambda m: _eval_a5(m, 64, 32), block_size=32), 2)
            row = {
                "seed": seed, "params": n_params, "sec": round(el, 1), "last_loss": round(last_loss, 4),
                "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "acc_8x": a8, "q4ls_4x": aq4,
            }
            runs.append(row)
            print(
                f"  {name:24s} s={seed:4d} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | "
                f"4x={a4:5.1f}% | 8x={a8:5.1f}% | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
                flush=True,
            )
            if name.startswith("CartanUnitary") and a1 >= 95.0:
                if best_unitary is None or a4 > best_unitary[0]:
                    best_unitary = (a4, name, ctor, seed, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            del model, opt, sched
            torch.cuda.empty_cache()

        n_pass = sum(1 for r in runs if r["acc_1x"] >= 95.0 and r["acc_4x"] >= 85.0)
        results[name] = {
            "params": runs[0]["params"],
            "n_seeds_pass_gate": n_pass,
            "n_seeds": len(runs),
            "mean_1x": round(statistics.mean(r["acc_1x"] for r in runs), 2),
            "mean_4x": round(statistics.mean(r["acc_4x"] for r in runs), 2),
            "mean_8x": round(statistics.mean(r["acc_8x"] for r in runs), 2),
            "runs": runs,
        }

    # Optional QAT4 test on the best grokked CartanUnitary checkpoint
    qat_out = None
    if best_unitary is not None:
        _, bname, bctor, bseed, bstate = best_unitary
        print(f"\n  [5.1A QAT4] Fine-tuning {bname} (s={bseed}) with STE Q4_0-LS for 2,500 steps...", flush=True)
        model = bctor().to(DEVICE)
        model.load_state_dict(bstate)
        model.qat_q4 = True
        opt_q = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=2500)
        g = torch.Generator().manual_seed(bseed + 999)
        t0 = time.perf_counter()
        model.train()
        for step in range(2500):
            xs, ys = sample_a5_batch(64, 16, g)
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            lg, _ = model(xs)
            loss = F.cross_entropy(lg.reshape(-1, V), ys.reshape(-1))
            opt_q.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_q.step()
            sched_q.step()
            if (step + 1) % 1000 == 0:
                print(f"    [QAT4] step {step+1}/2500 loss={loss.item():.4f}", flush=True)
        model.qat_q4 = False
        q4_1x = round(eval_q4_0_ls(model, lambda m: _eval_a5(m, 16, 0), block_size=32), 2)
        q4_2x = round(eval_q4_0_ls(model, lambda m: _eval_a5(m, 32, 16), block_size=32), 2)
        q4_4x = round(eval_q4_0_ls(model, lambda m: _eval_a5(m, 64, 32), block_size=32), 2)
        q4_8x = round(eval_q4_0_ls(model, lambda m: _eval_a5(m, 128, 64), block_size=32), 2)
        qat_out = {
            "source_model": bname, "seed": bseed, "sec": round(time.perf_counter() - t0, 1),
            "q4_0_ls": {"1x": q4_1x, "2x": q4_2x, "4x": q4_4x, "8x": q4_8x},
        }
        print(f"  => QAT4 {bname}: 1x={q4_1x}% | 2x={q4_2x}% | 4x={q4_4x}% | 8x={q4_8x}%", flush=True)
        del model, opt_q, sched_q
        torch.cuda.empty_cache()

    return {"models": results, "qat4_best": qat_out}


def run_part51b_overwrite_mqar(steps: int = 1600, seed: int = 42) -> dict:
    print("\n=== Pillar 5.1 Part B: Extreme 4x-8x Dynamic Overwrite MQAR (Matched ~86K Params) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    n_keys, n_vals = 128, 32
    V = n_keys + n_vals + 1

    specs = [
        ("TrueDense-k1(r=1,chi0=0)",    lambda: CartanDeltaNet(V, d_model=64, n_heads=8, n_layers=2, r_reflections=1, ff_expand=2.40, chunk_size=16, use_chi0=False)),
        ("TrueDense-k1(r=1,chi0=learn)",lambda: CartanDeltaNet(V, d_model=64, n_heads=8, n_layers=2, r_reflections=1, ff_expand=2.36, chunk_size=16, use_chi0=True)),
        ("Cartan-Delta(r=2,chi0=0)",    lambda: CartanDeltaNet(V, d_model=64, n_heads=8, n_layers=2, r_reflections=2, ff_expand=1.05, chunk_size=16, use_chi0=False)),
        ("Cartan-Delta(r=2,chi0=learn)",lambda: CartanDeltaNet(V, d_model=64, n_heads=8, n_layers=2, r_reflections=2, ff_expand=1.00, chunk_size=16, use_chi0=True)),
    ]

    results = {}
    for name, ctor in specs:
        wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.perf_counter()
        model.train()
        for step in range(steps):
            xs, qp, tgt, _ = sample_overwrite_mqar_batch(64, 12, 6, 8, n_keys=n_keys, n_vals=n_vals, rng=g)
            xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
            lg, _ = model(xs)
            bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
            loss = F.cross_entropy(lg[bi, qp].reshape(-1, V), tgt.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 800 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        el = time.perf_counter() - t0

        def ev_ow(nu, now, nq):
            model.eval()
            gg = torch.Generator().manual_seed(4000 + nu)
            corr, tot, ow_c, ow_t = 0, 0, 0, 0
            with torch.no_grad():
                for _ in range(12):
                    xs, qp, tgt, is_ow = sample_overwrite_mqar_batch(48, nu, now, nq, n_keys=n_keys, n_vals=n_vals, rng=gg)
                    xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                    lg, _ = model(xs)
                    bi = torch.arange(48, device=DEVICE).unsqueeze(1).expand_as(qp)
                    hit = lg[bi, qp].argmax(-1) == tgt
                    corr += hit.sum().item()
                    tot += tgt.numel()
                    ow_c += hit[is_ow].sum().item()
                    ow_t += is_ow.sum().item()
            return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

        a1, ow1 = ev_ow(12, 6, 8)
        a2, ow2 = ev_ow(24, 12, 16)
        a4, ow4 = ev_ow(48, 24, 32)
        a6, ow6 = ev_ow(72, 36, 48)
        a8, ow8 = ev_ow(96, 48, 64)
        aq4 = eval_q4_0_ls(model, lambda m: ev_ow(48, 24, 32)[0], block_size=32)

        row = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x": round(a1, 2), "ow_1x": round(ow1, 2),
            "acc_2x": round(a2, 2), "ow_2x": round(ow2, 2),
            "acc_4x": round(a4, 2), "ow_4x": round(ow4, 2),
            "acc_6x": round(a6, 2), "ow_6x": round(ow6, 2),
            "acc_8x": round(a8, 2), "ow_8x": round(ow8, 2),
            "q4ls_4x": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:28s} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%) | "
            f"6x={a6:5.1f}% | 8x={a8:5.1f}%(ow={ow8:4.1f}%) | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()
    return results


def run_part51c_8m_lm(steps: int = 1200, seed: int = 42) -> dict:
    print("\n=== Pillar 5.1 Part C: 8.2M TinyStoriesV2 LM (Muon 0.003, Triton WY, Param-Matched) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    specs = [
        ("TrueDense-k1(r=1,chi0=0)",     lambda: CartanDeltaNet(V, d_model=368, n_heads=8, n_layers=6, r_reflections=1, ff_expand=1.60, chunk_size=64, use_chi0=False)),
        ("TrueDense-k1(r=1,chi0=learn)", lambda: CartanDeltaNet(V, d_model=368, n_heads=8, n_layers=6, r_reflections=1, ff_expand=1.59, chunk_size=64, use_chi0=True)),
        ("Cartan-Delta(r=2,chi0=learn)", lambda: CartanDeltaNet(V, d_model=320, n_heads=8, n_layers=6, r_reflections=2, ff_expand=1.96, chunk_size=32, use_chi0=True)),
    ]

    results = {}
    for name, ctor in specs:
        wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        assert 8_100_000 <= n_params <= 8_300_000, f"{name} param count out of range: {n_params}"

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
                print(f"    [{name}] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
        metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
        row = {"params": n_params, "seed": seed, "sec": round(el, 1), "peak_vram_gb": peak_gb, **metrics}
        results[name] = row
        print(
            f"  {name:28s} | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | 1x={metrics['bpb_1x_256']:.4f} | "
            f"4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | Q4={metrics['q4_4x']:.4f} | "
            f"Q2={metrics['q2_4x']:.4f} | S_act={metrics['s_act']} ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()
    return results


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    p51a = run_part51a_a5()
    p51b = run_part51b_overwrite_mqar()
    p51c = run_part51c_8m_lm()

    a5_pass = any(v["n_seeds_pass_gate"] >= 2 for k, v in p51a["models"].items() if k.startswith("CartanUnitary"))
    td_mqar_4x = p51b["TrueDense-k1(r=1,chi0=0)"]["acc_4x"]
    ct_mqar_4x = p51b["Cartan-Delta(r=2,chi0=learn)"]["acc_4x"]
    td_mqar_8x = p51b["TrueDense-k1(r=1,chi0=0)"]["acc_8x"]
    ct_mqar_8x = p51b["Cartan-Delta(r=2,chi0=learn)"]["acc_8x"]
    td_lm = p51c["TrueDense-k1(r=1,chi0=0)"]
    ct_lm = p51c["Cartan-Delta(r=2,chi0=learn)"]

    gates = {
        "a5_ge_2of3_seeds_pass": a5_pass,
        "mqar_4x_gain_pp": round(ct_mqar_4x - td_mqar_4x, 2),
        "mqar_8x_gain_pp": round(ct_mqar_8x - td_mqar_8x, 2),
        "mqar_gain_ge_15pp": (ct_mqar_4x - td_mqar_4x >= 15.0) or (ct_mqar_8x - td_mqar_8x >= 15.0),
        "lm_4x_delta_vs_td": round(ct_lm["bpb_4x_1024"] - td_lm["bpb_4x_1024"], 4),
        "lm_4x_le_1.029": ct_lm["bpb_4x_1024"] <= 1.029,
        "lm_q4_intact": (ct_lm["q4_4x"] - ct_lm["bpb_4x_1024"]) <= 0.055,
    }
    out = {
        "part51a_a5_60state": p51a,
        "part51b_overwrite_mqar": p51b,
        "part51c_8m_lm_muon": p51c,
        "kill_gates": gates,
    }
    Path("results/results_v11_pillar51_cartan.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v11_pillar51_cartan.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
