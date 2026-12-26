"""Phase 7 Pillar 7B Benchmark: Resolvent-DeltaNet (Zero-Write Multi-Hop Readout).

  - Part 7B.1: Zero-CoT Multi-Hop Graph Traversal (2L ~125K, n_entities=64, train 1..4-hop, 2,500 steps).
               Controls: TrueDense-k1 (2L), StandardGPT (2L RoPE), Resolvent (M=4 fixed),
               Resolvent (stochastic M in {2,3,4,5}). Evaluates 2/3/4-hop + unseen 5/6-hop across M=[1..8].
  - Part 7B.2: 8.2M Byte LM (d=384, H=8, 6L, stochastic M in {1,2,3}, Muon 0.003, 1,200 steps, seed=42).
               Sweeps test-time M in [1, 2, 3, 4, 6] on 4x (1024) + full evaluate_full vs TD384-FP32.
"""

from __future__ import annotations

import json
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
from bench_v10_track4a import sample_multihop_chain_batch
from gpu_watchdog import wait_until_healthy
from hadamard_quant import HadamardTrueDenseLM
from models import StandardGPT, count_params
from muon_opt import MuonAdamW
from resolvent_delta import ResolventDeltaNet

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _tune_dff(ctor_fn, target: int, lo: int, hi: int, step: int = 16) -> int:
    best_ff, best_diff = lo, 10**12
    for ff in range(lo, hi + 1, step):
        d = abs(count_params(ctor_fn(ff)) - target)
        if d < best_diff:
            best_diff = d
            best_ff = ff
    return best_ff


def _eval_hop(model, hops: int, n_chains: int, n_ent: int, seed_off: int, n_hops_override: int | None = None) -> float:
    model.eval()
    gg = torch.Generator().manual_seed(9000 + seed_off)
    corr, tot = 0, 0
    with torch.no_grad():
        for _ in range(12):
            xs, ys, ms = sample_multihop_chain_batch(48, n_chains, (hops,), n_ent, gg)
            xs, ys, ms = xs.to(DEVICE), ys.to(DEVICE), ms.to(DEVICE)
            lg = model(xs, n_hops=n_hops_override)[0] if n_hops_override is not None else model(xs)[0]
            hit = lg[ms].argmax(-1) == ys[ms]
            corr += hit.sum().item()
            tot += ms.sum().item()
    return 100.0 * corr / max(tot, 1)


def _train_hop_one(name: str, ctor, steps: int = 2500, seed: int = 42, is_res: bool = False) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    n_ent = 64
    V = n_ent + 2
    set_seed(seed)
    model = ctor(V).to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        # Train on mixed 1..4-hop random-order chains (zero CoT)
        h_choice = (int(torch.randint(1, 5, (1,), generator=g).item()),)
        xs, ys, ms = sample_multihop_chain_batch(64, 4, h_choice, n_ent, g)
        xs, ys, ms = xs.to(DEVICE), ys.to(DEVICE), ms.to(DEVICE)
        lg, _ = model(xs)
        loss = F.cross_entropy(lg[ms], ys[ms])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = loss.item()
        if (step + 1) % 500 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    el = time.perf_counter() - t0

    row = {"params": n_params, "sec": round(el, 1), "last_loss": round(last_loss, 4)}
    for h in (2, 3, 4, 5, 6):
        row[f"{h}hop"] = round(_eval_hop(model, h, 4, n_ent, 100 * h), 2)
    if is_res:
        sweep = {}
        for mv in (1, 2, 3, 4, 5, 6, 8):
            sweep[f"M={mv}"] = {
                "4hop": round(_eval_hop(model, 4, 4, n_ent, 400, n_hops_override=mv), 2),
                "5hop": round(_eval_hop(model, 5, 4, n_ent, 500, n_hops_override=mv), 2),
                "6hop": round(_eval_hop(model, 6, 4, n_ent, 600, n_hops_override=mv), 2),
            }
        row["m_sweep"] = sweep
        row["res_gates"] = model.mean_res_gates()
    print(
        f"  {name:28s} | {n_params:6d}p | 2h={row['2hop']:5.1f}% | 3h={row['3hop']:5.1f}% | "
        f"4h={row['4hop']:5.1f}% | 5h={row['5hop']:5.1f}% | 6h={row['6hop']:5.1f}% ({el:.1f}s)",
        flush=True,
    )
    if is_res:
        print(
            "    -> 6hop M-sweep: " + " | ".join(f"M={mv}:{sweep[f'M={mv}']['6hop']:.1f}%" for mv in (1, 2, 3, 4, 5, 6, 8)),
            flush=True,
        )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part7b1_multihop() -> dict:
    print("\n=== Pillar 7B.1: Zero-CoT Multi-Hop Graph Traversal (2L ~125K, n_ent=64, 1..4-hop train) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    V = 66
    target = 125_000
    td_ff = _tune_dff(lambda ff: HadamardTrueDenseLM(V, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16), target, 64, 320, 32)
    rs_ff = _tune_dff(lambda ff: ResolventDeltaNet(V, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16, n_hops=4), target, 64, 320, 16)
    gpt_mult = min((3.0, 3.5, 4.0, 4.5, 5.0, 5.5), key=lambda fm: abs(count_params(StandardGPT(V, d_model=64, n_heads=4, n_layers=2, ff_mult=fm)) - target))
    res = {}
    res["TrueDense-k1(2L)"] = _train_hop_one(
        "TrueDense-k1(2L)",
        lambda v: HadamardTrueDenseLM(v, d_model=64, n_heads=8, n_layers=2, d_ff=td_ff, chunk_size=16),
    )
    res["StandardGPT(2L-RoPE)"] = _train_hop_one(
        "StandardGPT(2L-RoPE)",
        lambda v: StandardGPT(v, d_model=64, n_heads=4, n_layers=2, ff_mult=gpt_mult),
    )
    res["Resolvent(2L,M=4_fixed)"] = _train_hop_one(
        "Resolvent(2L,M=4_fixed)",
        lambda v: ResolventDeltaNet(v, d_model=64, n_heads=8, n_layers=2, d_ff=rs_ff, chunk_size=16, n_hops=4, stochastic_hops=False),
        is_res=True,
    )
    res["Resolvent(2L,stoch_M2..5)"] = _train_hop_one(
        "Resolvent(2L,stoch_M2..5)",
        lambda v: ResolventDeltaNet(v, d_model=64, n_heads=8, n_layers=2, d_ff=rs_ff, chunk_size=16, n_hops=4, stochastic_hops=True, hop_choices=(2, 3, 4, 5)),
        is_res=True,
    )
    return res


def run_part7b2_8m_lm(steps: int = 1200, seed: int = 42) -> dict:
    print("\n=== Pillar 7B.2: 8.2M Byte LM (Resolvent-DeltaNet stoch M in {1,2,3}, Muon 0.003) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    d_ff = _tune_dff(lambda ff: ResolventDeltaNet(V, d_model=384, n_heads=8, n_layers=6, d_ff=ff, chunk_size=64, n_hops=2), 8_211_424, 192, 512, 32)
    set_seed(seed)
    model = ResolventDeltaNet(
        V, d_model=384, n_heads=8, n_layers=6, d_ff=d_ff, chunk_size=64,
        n_hops=2, stochastic_hops=True, hop_choices=(1, 2, 3),
    ).to(DEVICE)
    n_params = count_params(model)
    print(f"  Resolvent-8.2M config: d=384, H=8, 6L, d_ff={d_ff}, params={n_params}", flush=True)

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
            print(f"    [Resolvent-8.2M] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    model.eval()
    m_sweep = {}
    best_m, best_b4 = 2, 1e9
    for mv in (1, 2, 3, 4, 6):
        for blk in model.blocks:
            blk.n_hops = mv
        b4 = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
        m_sweep[f"M={mv}_4x"] = b4
        if b4 < best_b4:
            best_b4 = b4
            best_m = mv
        print(f"    [Resolvent-8.2M eval] M={mv} -> 4x={b4:.4f}", flush=True)

    for blk in model.blocks:
        blk.n_hops = best_m
    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    p63 = json.loads(Path("results/results_v12_track63a_hadamard_q158.json").read_text(encoding="utf-8"))
    td384 = p63["models"]["TD384-FP32"]
    row = {
        "params": n_params, "d_ff": d_ff, "sec": round(el, 1), "peak_vram_gb": peak_gb,
        "best_m": best_m, "m_sweep_4x": m_sweep, "res_gates": model.mean_res_gates(), **metrics,
    }
    print(
        f"  Resolvent-8.2M (best M={best_m}) | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | "
        f"1x={metrics['bpb_1x_256']:.4f} | 4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | "
        f"Q4={metrics['q4_4x']:.4f} | Q2={metrics['q2_4x']:.4f} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return {"Resolvent-8.2M": row, "TD384-FP32(Phase6_ref)": {"sec": td384["sec"], "peak_vram_gb": td384["peak_vram_gb"], **td384["master"]}}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    mh = run_part7b1_multihop()
    lm = run_part7b2_8m_lm()

    td_h = mh["TrueDense-k1(2L)"]
    gp_h = mh["StandardGPT(2L-RoPE)"]
    rf_h = mh["Resolvent(2L,M=4_fixed)"]
    rs_h = mh["Resolvent(2L,stoch_M2..5)"]
    best_r = rs_h if rs_h["4hop"] >= rf_h["4hop"] else rf_h
    sw6 = rs_h["m_sweep"]
    lm_r = lm["Resolvent-8.2M"]
    lms = lm_r["m_sweep_4x"]

    gates = {
        "best_4hop": best_r["4hop"],
        "beats_td_4hop_pp": round(best_r["4hop"] - td_h["4hop"], 2),
        "beats_gpt_4hop_pp": round(best_r["4hop"] - gp_h["4hop"], 2),
        "beats_td_4hop_ge_35pp": (best_r["4hop"] - td_h["4hop"]) >= 35.0,
        "beats_gpt_4hop_ge_35pp": (best_r["4hop"] - gp_h["4hop"]) >= 35.0,
        "unseen_6hop_monotonic": (sw6["M=6"]["6hop"] > sw6["M=4"]["6hop"] > sw6["M=2"]["6hop"]),
        "lm_4x_le_1.025": lm_r["bpb_4x_1024"] <= 1.025,
        "lm_m_monotonic": (lms["M=4_4x"] < lms["M=2_4x"] < lms["M=1_4x"]),
    }
    out = {"part7b1_multihop": mh, "part7b2_8m_lm": lm, "kill_gates": gates}
    Path("results/results_v13_pillar7b_resolvent.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v13_pillar7b_resolvent.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
