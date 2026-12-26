"""Phase 6 Tracks 6.1 & 6.2: Muon-State DeltaNet & Asymmetric Nonlinear Triton DeltaNet (Poly2 / SwiGLU-Lift).

  - Part A: Extreme 4x-8x Dynamic Overwrite MQAR (n_keys=128, n_vals=32, without replacement, 1,600 steps)
            comparing TrueDense-k1, MuonState (Cubic/Quintic NS), Asym-Poly2/SwiGLU (Dk=3xDv=24, Triton WY),
            and Combo (best lift + best polar mode).
  - Part B: 8.2M TinyStoriesV2 LM under matched Muon(0.003, a1.5e-3) (1,200 steps, seed=42, Triton WY)
            comparing MuonState-8.2M, AsymLift-8.2M (Dk=92, Dv=46), and Combo-8.2M against Phase 5's
            TrueDense-k1(r=1, chi0=0) baseline (4x=1.0433, 8x=1.0263, Q4=1.0840, Q2=1.3263, 239.0s).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import deltaspin
from asymmetric_delta import AsymmetricLiftDeltaNet
from bench import DEVICE, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from gpu_watchdog import wait_until_healthy
from models import count_params
from muon_opt import MuonAdamW
from muon_state import MuonStateDeltaNet
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _run_mqar_one(name: str, ctor, steps: int = 1600, seed: int = 42) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    n_keys, n_vals = 128, 32
    V = n_keys + n_vals + 1
    set_seed(seed)
    model = ctor(V).to(DEVICE)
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
                corr += hit.sum().item(); tot += tgt.numel()
                ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
        return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

    a1, ow1 = ev_ow(12, 6, 8)
    a2, ow2 = ev_ow(24, 12, 16)
    a4, ow4 = ev_ow(48, 24, 32)
    a6, ow6 = ev_ow(72, 36, 48)
    a8, ow8 = ev_ow(96, 48, 64)
    aq4 = eval_q4_0_ls(model, lambda m: ev_ow(48, 24, 32)[0], block_size=32)
    pgates = model.mean_polar_gates() if hasattr(model, "mean_polar_gates") else []

    row = {
        "params": n_params, "sec": round(el, 1),
        "acc_1x": round(a1, 2), "ow_1x": round(ow1, 2),
        "acc_2x": round(a2, 2), "ow_2x": round(ow2, 2),
        "acc_4x": round(a4, 2), "ow_4x": round(ow4, 2),
        "acc_6x": round(a6, 2), "ow_6x": round(ow6, 2),
        "acc_8x": round(a8, 2), "ow_8x": round(ow8, 2),
        "q4ls_4x": round(aq4, 2),
        "polar_gates_mean": pgates,
    }
    print(
        f"  {name:28s} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%) | "
        f"6x={a6:5.1f}% | 8x={a8:5.1f}%(ow={ow8:4.1f}%) | Q4@4x={aq4:5.1f}% | g={pgates} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part_a_mqar() -> tuple[dict, str, str]:
    print("\n=== Track 6.1 & 6.2 Part A: Overwrite MQAR Screen (Matched ~120-125K, 1,600 Steps) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    res = {}
    res["TrueDense-k1(baseline)"] = _run_mqar_one(
        "TrueDense-k1(baseline)",
        lambda V: MuonStateDeltaNet(V, d_model=64, n_heads=8, n_layers=2, ff_expand=2.40, chunk_size=16, polar_mode="none"),
    )
    res["MuonState-Cubic(2st)"] = _run_mqar_one(
        "MuonState-Cubic(2st)",
        lambda V: MuonStateDeltaNet(V, d_model=64, n_heads=8, n_layers=2, ff_expand=2.40, chunk_size=16, polar_mode="cubic", ns_steps=2),
    )
    res["MuonState-Quintic(2st)"] = _run_mqar_one(
        "MuonState-Quintic(2st)",
        lambda V: MuonStateDeltaNet(V, d_model=64, n_heads=8, n_layers=2, ff_expand=2.40, chunk_size=16, polar_mode="quintic", ns_steps=2),
    )
    res["Asym-Poly2(Dk=3xDv=24)"] = _run_mqar_one(
        "Asym-Poly2(Dk=3xDv=24)",
        lambda V: AsymmetricLiftDeltaNet(V, d_model=64, n_heads=8, n_layers=2, lift_type="poly2", lift_mult=3, ff_expand=2.25, chunk_size=16, polar_mode="none"),
    )
    res["Asym-SwiGLU(Dk=3xDv=24)"] = _run_mqar_one(
        "Asym-SwiGLU(Dk=3xDv=24)",
        lambda V: AsymmetricLiftDeltaNet(V, d_model=64, n_heads=8, n_layers=2, lift_type="swiglu", lift_mult=3, ff_expand=2.15, chunk_size=16, polar_mode="none"),
    )

    best_polar = "cubic" if res["MuonState-Cubic(2st)"]["acc_4x"] >= res["MuonState-Quintic(2st)"]["acc_4x"] else "quintic"
    best_lift = "poly2" if res["Asym-Poly2(Dk=3xDv=24)"]["acc_4x"] >= res["Asym-SwiGLU(Dk=3xDv=24)"]["acc_4x"] else "swiglu"
    combo_ff = 2.25 if best_lift == "poly2" else 2.15
    combo_name = f"Combo-{best_lift}+{best_polar}"
    res[combo_name] = _run_mqar_one(
        combo_name,
        lambda V: AsymmetricLiftDeltaNet(V, d_model=64, n_heads=8, n_layers=2, lift_type=best_lift, lift_mult=3, ff_expand=combo_ff, chunk_size=16, polar_mode=best_polar, ns_steps=2),
    )
    print(f"  => Promoting best_polar={best_polar}, best_lift={best_lift} to Part B 8.2M LM!", flush=True)
    return res, best_polar, best_lift


def _tune_asym_ff(lift_type: str, target: int = 8_203_000) -> float:
    best_ff, best_diff = 1.56, 10**9
    for k in range(135, 166):
        ff = k / 100.0
        m = AsymmetricLiftDeltaNet(256, d_model=368, n_heads=8, n_layers=6, lift_type=lift_type, lift_mult=2, ff_expand=ff, chunk_size=64, polar_mode="none")
        d = abs(count_params(m) - target)
        if d < best_diff:
            best_diff = d
            best_ff = ff
    return best_ff


def _run_8m_one(name: str, ctor, tr_data, va_data, steps: int = 1200, seed: int = 42) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1
    set_seed(seed)
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    assert 8_100_000 <= n_params <= 8_320_000, f"{name} param count out of range: {n_params}"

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
    pgates = model.mean_polar_gates() if hasattr(model, "mean_polar_gates") else []
    row = {"params": n_params, "seed": seed, "sec": round(el, 1), "peak_vram_gb": peak_gb, "polar_gates_mean": pgates, **metrics}
    print(
        f"  {name:30s} | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | 1x={metrics['bpb_1x_256']:.4f} | "
        f"4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | Q4={metrics['q4_4x']:.4f} | "
        f"Q2={metrics['q2_4x']:.4f} | S_act={metrics['s_act']} | g={pgates} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part_b_8m_lm(best_polar: str, best_lift: str) -> dict:
    print(f"\n=== Track 6.1 & 6.2 Part B: 8.2M Muon(0.003) LM (polar={best_polar}, lift={best_lift}) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    p51 = json.loads(Path("results/results_v11_pillar51_cartan.json").read_text(encoding="utf-8"))
    td_ref = p51["part51c_8m_lm_muon"]["TrueDense-k1(r=1,chi0=0)"]
    asym_ff = _tune_asym_ff(best_lift)
    print(f"  Matched Asym({best_lift}, Dk=92, Dv=46) ff_expand={asym_ff:.2f}", flush=True)

    res = {"TrueDense-k1-8.2M(Phase5_ref)": td_ref}
    res[f"MuonState-{best_polar}-8.2M"] = _run_8m_one(
        f"MuonState-{best_polar}-8.2M",
        lambda: MuonStateDeltaNet(256, d_model=368, n_heads=8, n_layers=6, ff_expand=1.60, chunk_size=64, polar_mode=best_polar, ns_steps=2),
        tr_data, va_data,
    )
    res[f"AsymLift-{best_lift}-8.2M"] = _run_8m_one(
        f"AsymLift-{best_lift}-8.2M",
        lambda: AsymmetricLiftDeltaNet(256, d_model=368, n_heads=8, n_layers=6, lift_type=best_lift, lift_mult=2, ff_expand=asym_ff, chunk_size=64, polar_mode="none"),
        tr_data, va_data,
    )
    res[f"Combo-{best_lift}+{best_polar}-8.2M"] = _run_8m_one(
        f"Combo-{best_lift}+{best_polar}-8.2M",
        lambda: AsymmetricLiftDeltaNet(256, d_model=368, n_heads=8, n_layers=6, lift_type=best_lift, lift_mult=2, ff_expand=asym_ff, chunk_size=64, polar_mode=best_polar, ns_steps=2),
        tr_data, va_data,
    )
    return res


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    mqar, best_polar, best_lift = run_part_a_mqar()
    lm = run_part_b_8m_lm(best_polar, best_lift)

    td_m = mqar["TrueDense-k1(baseline)"]
    p_m = mqar[f"MuonState-{'Cubic' if best_polar == 'cubic' else 'Quintic'}(2st)"]
    l_m = mqar[f"Asym-{'Poly2' if best_lift == 'poly2' else 'SwiGLU'}(Dk=3xDv=24)"]
    p_lm = lm[f"MuonState-{best_polar}-8.2M"]
    l_lm = lm[f"AsymLift-{best_lift}-8.2M"]
    c_lm = lm[f"Combo-{best_lift}+{best_polar}-8.2M"]

    gates = {
        "best_polar": best_polar,
        "best_lift": best_lift,
        "t61_mqar_4x_gain_pp": round(p_m["acc_4x"] - td_m["acc_4x"], 2),
        "t61_mqar_8x_gain_pp": round(p_m["acc_8x"] - td_m["acc_8x"], 2),
        "t61_mqar_ge_12pp": (p_m["acc_4x"] - td_m["acc_4x"] >= 12.0) or (p_m["acc_8x"] - td_m["acc_8x"] >= 12.0),
        "t61_lm_4x_le_1.028": p_lm["bpb_4x_1024"] <= 1.028,
        "t62_mqar_4x_gain_pp": round(l_m["acc_4x"] - td_m["acc_4x"], 2),
        "t62_mqar_8x_gain_pp": round(l_m["acc_8x"] - td_m["acc_8x"], 2),
        "t62_mqar_ge_20pp": (l_m["acc_4x"] - td_m["acc_4x"] >= 20.0) and (l_m["acc_8x"] - td_m["acc_8x"] >= 20.0),
        "t62_lm_4x_le_1.028": l_lm["bpb_4x_1024"] <= 1.028,
        "combo_lm_4x_le_1.028": c_lm["bpb_4x_1024"] <= 1.028,
    }
    out = {"part_a_mqar": mqar, "part_b_8m_lm": lm, "kill_gates": gates}
    Path("results/results_v12_track61_62_fastmem.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v12_track61_62_fastmem.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
