"""Phase 3 Pillar 3 Benchmark: Loxo-Cayley (Non-Abelian A_5) & GeoDEQ (O(1)-VRAM 2-Hop Chained Recall).

Tests both Pillar 3 kill-gates with zero curriculum and matched ~75-85K parameters:
  - Part 3A: 60-state non-solvable alternating group A_5 (uniform random over all 60 elements, ZERO curriculum!),
             plus D_4 and Z_2 verification.
             Kill-gate 3A: >95% ID and >80% 4x OOD on A_5 with zero curriculum.
  - Part 3B: Empirical CUDA O(1)-VRAM-in-depth proof (K=4 vs K=16 vs K=64) + random-order zero-CoT
             2-hop chained associative recall (A->B, B->C, ?A->C) from 20% to >90% ID / >70% 2x OOD.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v3_algo import sample_2hop_chain_batch, sample_d4_batch, sample_parity_batch
from bench_v7_audit import CleanKroneckerDeltaNet
from geodeq import GeoDEQModel
from geospin import GeoSphereDelta
from loxo_cayley import LoxoCayleyNet, UnitaryLoxoCayleyNet
from models import GRUControl, LoopedGPT, count_params
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build_a5_table() -> torch.Tensor:
    """Build exact 60x60 multiplication table of the non-solvable simple group A_5 (even permutations of S_5)."""
    even_perms = []
    for p in itertools.permutations(range(5)):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        if inv % 2 == 0:
            even_perms.append(p)
    assert len(even_perms) == 60
    idx = {p: i for i, p in enumerate(even_perms)}
    table = torch.zeros(60, 60, dtype=torch.long)
    for i, pa in enumerate(even_perms):
        for j, pb in enumerate(even_perms):
            # Composition (pa o pb)(k) = pa[pb[k]]
            comp = tuple(pa[pb[k]] for k in range(5))
            table[i, j] = idx[comp]
    assert not (table == table.T).all(), "A_5 must be non-abelian"
    # Verify exact element order distribution of A_5: {1: 1, 2: 15, 3: 20, 5: 24}
    id_elem = idx[(0, 1, 2, 3, 4)]
    orders = {}
    for g in range(60):
        cur, k = g, 1
        while cur != id_elem:
            cur = int(table[cur, g])
            k += 1
        orders[k] = orders.get(k, 0) + 1
    assert orders == {1: 1, 2: 15, 3: 20, 5: 24}, f"Unexpected A_5 orders: {orders}"
    return table


A5_TABLE = build_a5_table()


def sample_a5_batch(batch_size: int, seq_len: int, rng: torch.Generator):
    """Uniform random sampling over ALL 60 elements of A_5 (ZERO curriculum!)."""
    xs = torch.randint(0, 60, (batch_size, seq_len), generator=rng)
    ys = torch.empty_like(xs)
    cur = xs[:, 0]
    ys[:, 0] = cur
    for t in range(1, seq_len):
        cur = A5_TABLE[cur, xs[:, t]]
        ys[:, t] = cur
    return xs, ys


def run_part3a_a5_and_groups(seed: int = 42, existing: dict | None = None) -> dict:
    print("\n=== PART 3A: Non-Solvable 60-State A_5 (ZERO Curriculum!) + D_4 / Z_2 ===", flush=True)
    res = existing if existing is not None else {"a5_60state": {}, "d4_and_z2_check": {}}
    res.setdefault("a5_60state", {})
    res.setdefault("d4_and_z2_check", {})

    # 1. Full 60-state A_5 (Train L=16 -> OOD 2x=32, 4x=64, 8x=128)
    V = 60
    a5_specs = [
        ("GeoSphere-k2(baseline)",  lambda: GeoSphereDelta(V, 48, 2, 8, d_sphere=12, n_layers=2, ff_expand=2.0, chunk_size=16), 2000, 4e-3),
        ("Kronecker-k2(baseline)",  lambda: CleanKroneckerDeltaNet(V, 48, 2, 8, n_layers=2, ff_expand=2.0, chunk_size=16), 2000, 4e-3),
        ("LoxoCayley(SO3,8H)",      lambda: LoxoCayleyNet(V, d_model=80, n_heads=8, d_rot=3, d_sphere=16, n_layers=2, ff_expand=1.45, conv_k=1), 2000, 4e-3),
        ("LoxoCayley(SO4,6H)",      lambda: LoxoCayleyNet(V, d_model=64, n_heads=6, d_rot=4, d_sphere=16, n_layers=2, ff_expand=1.30, conv_k=1), 2000, 4e-3),
        ("GRUControl(128)",         lambda: GRUControl(V, d_model=128, n_layers=1), 3000, 4e-3),
        ("Unitary-1xRank2Loxo-SO3", lambda: UnitaryLoxoCayleyNet(V, n_heads=4, d_rot=3, d_hid=160, mode="rank2_loxo"), 6000, 4e-3),
        ("Unitary-FullSkew-SO5",    lambda: UnitaryLoxoCayleyNet(V, n_heads=4, d_rot=5, d_hid=160, mode="full_skew"), 6000, 4e-3),
        ("Unitary-2xRank2Loxo-SO5", lambda: UnitaryLoxoCayleyNet(V, n_heads=4, d_rot=5, d_hid=160, mode="rank2x2_loxo"), 6000, 4e-3),
    ]
    for name, ctor, steps, lr_val in a5_specs:
        if name in res["a5_60state"]:
            print(f"  [SKIP cached] {name}", flush=True)
            continue
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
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
            if (step + 1) % 1000 == 0:
                print(f"    [{name} A_5] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

        def ev_a5(L, st):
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

        a1, a2, a4, a8 = ev_a5(16, 0), ev_a5(32, 16), ev_a5(64, 32), ev_a5(128, 64)
        aq4 = eval_q4_0_ls(model, lambda m: ev_a5(64, 32), block_size=32)
        res["a5_60state"][name] = {
            "params": n_params, "sec": round(el, 1), "steps": steps,
            "acc_1x_16": round(a1, 2), "ood_2x_tail": round(a2, 2),
            "ood_4x_tail": round(a4, 2), "ood_8x_tail": round(a8, 2),
            "q4ls_4x_tail": round(aq4, 2),
        }
        print(
            f"  {name:24s} [A_5 60st] {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | "
            f"4x={a4:5.1f}% | 8x={a8:5.1f}% | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()

    # 2. Quick verification of LoxoCayley(SO4) on D_4 and Z_2
    for key, sampler, n_cls, stp in [("parity_z2", sample_parity_batch, 2, 600), ("dihedral_d4", sample_d4_batch, 8, 900)]:
        if key in res["d4_and_z2_check"]:
            print(f"  [SKIP cached] {key}", flush=True)
            continue
        Vg = max(3, n_cls)
        set_seed(seed)
        model = LoxoCayleyNet(Vg, d_model=48, n_heads=4, d_rot=4, d_sphere=12, n_layers=2, ff_expand=1.4, conv_k=1).to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stp)
        g = torch.Generator().manual_seed(seed)
        t0 = time.time()
        model.train()
        for _ in range(stp):
            xs, ys = sampler(64, 16, g)
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            lg, _ = model(xs)
            loss = F.cross_entropy(lg[..., :n_cls].reshape(-1, n_cls), ys.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        el = time.time() - t0

        def ev_g(L, st):
            model.eval()
            gg = torch.Generator().manual_seed(6000 + L)
            corr, tot = 0, 0
            with torch.no_grad():
                for _ in range(12):
                    xs, ys = sampler(64, L, gg)
                    xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                    lg, _ = model(xs)
                    corr += (lg[:, st:, :n_cls].argmax(-1) == ys[:, st:]).sum().item()
                    tot += ys[:, st:].numel()
            return 100.0 * corr / tot

        a1, a4, a8 = ev_g(16, 0), ev_g(64, 32), ev_g(128, 64)
        res["d4_and_z2_check"][key] = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x_16": round(a1, 2), "ood_4x_tail": round(a4, 2), "ood_8x_tail": round(a8, 2),
        }
        print(f"  LoxoCayley(SO4)          [{key:8s}] {n_params:6d}p | 1x={a1:5.1f}% | 4x={a4:5.1f}% | 8x={a8:5.1f}% ({el:.1f}s)", flush=True)
        del model, opt, sched
        torch.cuda.empty_cache()

    return res


def run_part3b_geodeq_2hop(steps: int = 2000, seed: int = 42, existing: dict | None = None) -> dict:
    print("\n=== PART 3B: GeoDEQ O(1)-VRAM Proof & Zero-CoT Random-Order 2-Hop Chained Recall ===", flush=True)
    V = 3 * 32 + 1  # 97

    # 1. Empirical CUDA O(1)-VRAM-in-depth proof (K=4 vs K=16 vs K=64 during training backward!)
    vram_proof = existing.get("o1_vram_proof", {}) if existing else {}
    if not vram_proof:
        x_v = torch.randint(0, V, (32, 64), device=DEVICE)
        for k_test in [4, 16, 32, 64]:
            set_seed(0)
            m = GeoDEQModel(V, n_groups=48, k_factor=2, n_heads=8, d_sphere=12, k_max=k_test, k_diff_tail=2, n_bwd_neumann=3, stochastic_k=False).to(DEVICE)
            m.train()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            lg, eq = m(x_v, n_loops=k_test)
            (lg.pow(2).mean() + 0.01 * eq).backward()
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            vram_proof[f"K={k_test}_peak_vram_mb"] = peak_mb
            del m, lg, eq
            torch.cuda.empty_cache()
    print(f"  GeoDEQ O(1)-VRAM Proof (B=32, T=64 backward): {vram_proof}", flush=True)

    # 2. Random-order zero-CoT 2-hop chained recall (exact bench_v3_algo task, matched ~75K params!)
    specs = [
        ("GeoSphere-k2(3L)",               lambda: GeoSphereDelta(V, 40, 2, 8, d_sphere=10, n_layers=3, ff_expand=1.9, chunk_size=32), 0.0),
        ("LoopedGPT(K=4)",                 lambda: LoopedGPT(V, d_model=80, n_heads=4, n_loops=4, ff_mult=2.0), 0.0),
        ("GeoDEQ-LeafFP(tail=2,Neumann3)", lambda: GeoDEQModel(V, 64, 2, 8, d_sphere=16, ff_expand=1.6, chunk_size=32, k_max=6, k_diff_tail=2, n_bwd_neumann=3, eps_halt=0.08, stochastic_k=True), 0.02),
        ("GeoDEQ(tail=1,JFB-Neumann4)",    lambda: GeoDEQModel(V, 64, 2, 8, d_sphere=16, ff_expand=1.6, chunk_size=32, k_max=6, k_diff_tail=1, n_bwd_neumann=4, eps_halt=0.08, stochastic_k=True), 0.02),
    ]

    results = existing.get("two_hop_recall", {}) if existing else {}
    for name, ctor, eq_w in specs:
        if name in results:
            print(f"  [SKIP cached] {name}", flush=True)
            continue
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
        for step in range(steps):
            xs, qp, tgt = sample_2hop_chain_batch(64, n_chains=8, n_queries=6, rng=g)
            xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
            lg, eq_loss = model(xs)
            bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
            loss = F.cross_entropy(lg[bi, qp].reshape(-1, V), tgt.reshape(-1)) + eq_w * eq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 1000 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

        def ev_2h(nch, nq, nl=None, eps_h=None):
            model.eval()
            gg = torch.Generator().manual_seed(7000 + nch)
            corr, tot, hsteps = 0, 0, []
            with torch.no_grad():
                for _ in range(14):
                    xs, qp, tgt = sample_2hop_chain_batch(64, nch, nq, rng=gg)
                    xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
                    if isinstance(model, GeoDEQModel):
                        lg, _ = model(xs, n_loops=nl, eps_halt=eps_h)
                        hsteps.append(model.last_halt_steps)
                    else:
                        lg, _ = model(xs, n_loops=nl)
                    bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
                    corr += (lg[bi, qp].argmax(-1) == tgt).sum().item()
                    tot += tgt.numel()
            return 100.0 * corr / tot, (sum(hsteps) / len(hsteps) if hsteps else None)

        a1, hs1 = ev_2h(8, 6)
        a2, hs2 = ev_2h(16, 12)
        a3, hs3 = ev_2h(24, 16)
        ak32, hs32 = ev_2h(16, 12, nl=32, eps_h=0.05) if isinstance(model, GeoDEQModel) else (None, None)
        ak32_nohalt, _ = ev_2h(16, 12, nl=32, eps_h=0.0) if isinstance(model, GeoDEQModel) else (None, None)
        aq4 = eval_q4_0_ls(model, lambda m: ev_2h(16, 12)[0], block_size=32)

        row = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x_8ch": round(a1, 2), "acc_2x_16ch": round(a2, 2), "acc_3x_24ch": round(a3, 2),
            "acc_2x_k32_halt": round(ak32, 2) if ak32 is not None else None,
            "acc_2x_k32_nohalt": round(ak32_nohalt, 2) if ak32_nohalt is not None else None,
            "mean_halt_steps_2x": round(hs2, 2) if hs2 is not None else None,
            "mean_halt_steps_k32": round(hs32, 2) if hs32 is not None else None,
            "q4ls_2x": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:28s} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | 3x={a3:5.1f}% | "
            f"K32(halt)={str(row['acc_2x_k32_halt']):>5s}(steps={str(row['mean_halt_steps_k32']):>4s}) | "
            f"K32(full)={str(row['acc_2x_k32_nohalt']):>5s} | Q4@2x={aq4:5.1f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()

    return {"o1_vram_proof": vram_proof, "two_hop_recall": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["check", "3a", "3b", "all"], default="all")
    args = ap.parse_args()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    from loxo_cayley import self_check as sc_loxo
    from geodeq import self_check as sc_deq
    sc_loxo()
    sc_deq()
    if args.part == "check":
        return

    out_path = Path("results_v9_pillar3.json")
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if args.part in ("3a", "all"):
        out["part3a_loxo_cayley"] = run_part3a_a5_and_groups(existing=out.get("part3a_loxo_cayley"))
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.part in ("3b", "all"):
        out["part3b_geodeq"] = run_part3b_geodeq_2hop(existing=out.get("part3b_geodeq"))
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
