"""Phase 6 Track 6.3B: Near-Identity Paired Reflections on 60-State Non-Solvable A_5 (3 Seeds, 0 Curriculum).

Tests the exact Phase 5.1A gradient-scrambling diagnosis: parameterizing k_2 = norm(a + delta) with
delta ~ N(0, 0.05) initializes every token transition at H_2 H_1 = I + O(eps) in SO(d_rot) while
still spanning exact 180-deg rotations once trained. If any variant groks (>=95% ID), runs 2,500-step
STE Q4_0-LS QAT to test whether normalized unit-reflection embeddings break Phase 3's 3.07% collapse.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v9_pillar3 import sample_a5_batch
from cartan_delta import CartanUnitaryTracker
from gpu_watchdog import wait_until_healthy
from models import count_params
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


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    V, steps = 60, 6000
    seeds = (42, 137, 2026)
    specs = [
        ("CartanNearID-r2-SO3", lambda: CartanUnitaryTracker(V, n_heads=6, d_rot=3, r_reflections=2, d_hid=160, near_id_eps=0.05)),
        ("CartanNearID-r2-SO5", lambda: CartanUnitaryTracker(V, n_heads=4, d_rot=5, r_reflections=2, d_hid=160, near_id_eps=0.05)),
        ("CartanNearID-r4-SO5", lambda: CartanUnitaryTracker(V, n_heads=4, d_rot=5, r_reflections=4, d_hid=152, near_id_eps=0.05)),
    ]

    results = {}
    best_grok = None
    for name, ctor in specs:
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
                f"  {name:22s} s={seed:4d} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | "
                f"4x={a4:5.1f}% | 8x={a8:5.1f}% | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
                flush=True,
            )
            if a1 >= 95.0 and (best_grok is None or a4 > best_grok[0]):
                best_grok = (a4, name, ctor, seed, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            del model, opt, sched
            torch.cuda.empty_cache()

        n_pass = sum(1 for r in runs if r["acc_1x"] >= 95.0 and r["acc_4x"] >= 85.0)
        results[name] = {
            "params": runs[0]["params"],
            "n_seeds_pass": n_pass,
            "mean_1x": round(statistics.mean(r["acc_1x"] for r in runs), 2),
            "mean_4x": round(statistics.mean(r["acc_4x"] for r in runs), 2),
            "mean_8x": round(statistics.mean(r["acc_8x"] for r in runs), 2),
            "runs": runs,
        }

    qat_out = None
    if best_grok is not None:
        _, bname, bctor, bseed, bstate = best_grok
        print(f"\n  [6.3B QAT4] Fine-tuning {bname} (s={bseed}) with STE Q4_0-LS for 2,500 steps...", flush=True)
        model = bctor().to(DEVICE)
        model.load_state_dict(bstate)
        model.qat_q4 = True
        opt_q = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=2500)
        g = torch.Generator().manual_seed(bseed + 777)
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

    a5_pass = any(v["n_seeds_pass"] >= 2 for v in results.values())
    qat_pass = bool(qat_out and qat_out["q4_0_ls"]["4x"] >= 90.0)
    out = {
        "models": results,
        "qat4_best": qat_out,
        "kill_gates": {"a5_ge_2of3_seeds_pass": a5_pass, "qat4_4x_ge_90": qat_pass},
    }
    Path("results/results_v12_track63b_a5_nearid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v12_track63b_a5_nearid.json | GATES={out['kill_gates']}", flush=True)


if __name__ == "__main__":
    main()
