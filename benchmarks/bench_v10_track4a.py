"""Phase 4 Track 4A: 4-Bit-Exact A_5 (Loxo-Cayley STE QAT) & Contractive Multi-Hop GeoDEQ (1..4-Hop, K=2..64).

  - Part 4A.1: Unitary-2xRank2Loxo-SO5-QAT4 on 60-state non-solvable A_5 (0 curriculum, 2500 FP32 warmup + 3500 STE Q4_0-LS).
      Kill-gate 4A.1: deployed Q4_0-LS 4x (64) >= 90.0% (up from 3.07% PTQ collapse) and 1x >= 95.0%.
  - Part 4A.2: Contractive variable-hop GeoDEQ trained on mixed 1..3-hop random-order chains (ZERO CoT, O(1) VRAM proven),
      evaluated across K in [2, 4, 6, 8, 12, 16, 32, 64] on 2-hop, 3-hop, AND unseen 4-hop chains.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v9_pillar3 import sample_a5_batch
from geodeq import GeoDEQModel
from geospin import GeoSphereDelta
from gpu_watchdog import wait_until_healthy
from loxo_cayley import UnitaryLoxoCayleyNet
from models import count_params
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def sample_multihop_chain_batch(
    batch_size: int,
    n_chains: int,
    hops_choices: tuple[int, ...],
    n_entities: int,
    rng: torch.Generator,
    shuffle_edges: bool = True,
):
    """Random-order directed chains A->B->...->leaf with strictly disjoint nodes per episode (zero CoT).

    Tokens: 0..n_entities-1 are entities; SEP=n_entities; QTOK=n_entities+1.
    Returns (x, y, mask) where mask==True strictly at query-answer positions.
    """
    sep = n_entities
    qtok = n_entities + 1
    edges_per_chain_max = max(hops_choices)
    # Build padded fixed-length sequences cleanly per episode using Python ints -> GPU tensor
    seqs_x, seqs_y, seqs_m = [], [], []
    # Fixed edge count per batch ensures clean rectangular tensor when hops_choices has 1 entry;
    # for mixed hops we pick per-chain lengths inside each episode.
    max_edges = n_chains * edges_per_chain_max
    seq_len = max_edges * 3 + n_chains * 2
    for b in range(batch_size):
        # Sample enough unique entities for this episode
        needed = n_chains * (edges_per_chain_max + 1)
        assert needed <= n_entities, f"Need {needed} entities, have {n_entities}"
        perm = torch.randperm(n_entities, generator=rng)[:needed].tolist()
        pos = 0
        edges = []
        queries = []
        for _ in range(n_chains):
            h = int(hops_choices[int(torch.randint(0, len(hops_choices), (1,), generator=rng).item())])
            nodes = perm[pos : pos + h + 1]
            pos += h + 1
            for i in range(h):
                edges.append((nodes[i], nodes[i + 1]))
            queries.append((nodes[0], nodes[-1]))
        if shuffle_edges:
            ep = torch.randperm(len(edges), generator=rng).tolist()
            edges = [edges[i] for i in ep]
        qp = torch.randperm(len(queries), generator=rng).tolist()
        queries = [queries[i] for i in qp]

        row = []
        for src, dst in edges:
            row.extend([src, dst, sep])
        # Pad edge section with SEP if mixed hops produced fewer edges
        while len(row) < max_edges * 3:
            row.append(sep)
        tgt = [0] * len(row)
        msk = [False] * len(row)
        for q_src, q_leaf in queries:
            row.extend([qtok, q_src])
            tgt.extend([0, q_leaf])
            msk.extend([False, True])
        seqs_x.append(row)
        seqs_y.append(tgt)
        seqs_m.append(msk)
    return (
        torch.tensor(seqs_x, dtype=torch.long),
        torch.tensor(seqs_y, dtype=torch.long),
        torch.tensor(seqs_m, dtype=torch.bool),
    )


def run_part4a1_a5_qat4(seed: int = 42) -> dict:
    print("\n=== PART 4A.1: 4-Bit STE QAT Unitary-2xRank2Loxo-SO5 on 60-State A_5 (0 Curriculum) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    V, fp_steps, qat_steps = 60, 6000, 2500
    set_seed(seed)
    model = UnitaryLoxoCayleyNet(V, n_heads=4, d_rot=5, d_hid=160, mode="rank2x2_loxo", qat_q4=False).to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=fp_steps)
    g = torch.Generator().manual_seed(seed)

    t0 = time.time()
    model.train()
    grok_step = fp_steps
    for step in range(fp_steps):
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
            print(f"    [A_5 FP32] step {step+1}/{fp_steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        if step >= 1500 and loss.item() < 0.05:
            grok_step = step + 1
            print(f"    [A_5 FP32] Grokked at step {grok_step} (loss={loss.item():.4f}) -> starting STE Q4_0-LS QAT!", flush=True)
            break

    # Stage 2: STE Q4_0-LS fine-tuning from grokked FP32 solution (exact Lie generators quantized!)
    model.qat_q4 = True
    opt_q = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=qat_steps)
    for step in range(qat_steps):
        xs, ys = sample_a5_batch(64, 16, g)
        xs, ys = xs.to(DEVICE), ys.to(DEVICE)
        lg, _ = model(xs)
        loss = F.cross_entropy(lg.reshape(-1, V), ys.reshape(-1))
        opt_q.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_q.step()
        sched_q.step()
        if (step + 1) % 500 == 0:
            print(f"    [A_5 QAT4] step {step+1}/{qat_steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0
    steps = grok_step + qat_steps
    warmup = grok_step

    def ev_a5(m, L, st):
        m.eval()
        gg = torch.Generator().manual_seed(5000 + L)
        corr, tot = 0, 0
        with torch.no_grad():
            for _ in range(12):
                xs, ys = sample_a5_batch(64, L, gg)
                xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                lg, _ = m(xs)
                corr += (lg[:, st:].argmax(-1) == ys[:, st:]).sum().item()
                tot += ys[:, st:].numel()
        return 100.0 * corr / tot

    # Evaluate FP32 weights (qat_q4=False) AND deployed Q4_0-LS weights (eval_q4_0_ls replaces params with exact Q4_0-LS)
    model.qat_q4 = False
    fp_1x = round(ev_a5(model, 16, 0), 2)
    fp_2x = round(ev_a5(model, 32, 16), 2)
    fp_4x = round(ev_a5(model, 64, 32), 2)
    fp_8x = round(ev_a5(model, 128, 64), 2)
    q4_1x = round(eval_q4_0_ls(model, lambda m: ev_a5(m, 16, 0), block_size=32), 2)
    q4_2x = round(eval_q4_0_ls(model, lambda m: ev_a5(m, 32, 16), block_size=32), 2)
    q4_4x = round(eval_q4_0_ls(model, lambda m: ev_a5(m, 64, 32), block_size=32), 2)
    q4_8x = round(eval_q4_0_ls(model, lambda m: ev_a5(m, 128, 64), block_size=32), 2)

    gate_pass = (q4_4x >= 90.0) and (q4_1x >= 95.0)
    out = {
        "params": n_params,
        "sec": round(el, 1),
        "steps": steps,
        "warmup_fp32_steps": warmup,
        "fp32": {"1x_16": fp_1x, "2x_32": fp_2x, "4x_64": fp_4x, "8x_128": fp_8x},
        "q4_0_ls": {"1x_16": q4_1x, "2x_32": q4_2x, "4x_64": q4_4x, "8x_128": q4_8x},
        "kill_gate_pass": gate_pass,
    }
    print(
        f"  A_5 QAT4 | {n_params}p | FP32: 1x={fp_1x}% 2x={fp_2x}% 4x={fp_4x}% 8x={fp_8x}% | "
        f"Q4_0-LS: 1x={q4_1x}% 2x={q4_2x}% 4x={q4_4x}% 8x={q4_8x}% | GATE={'PASS' if gate_pass else 'FAIL'} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return out


def run_part4a2_contractive_geodeq(seed: int = 42) -> dict:
    print("\n=== PART 4A.2: Contractive Variable-Hop GeoDEQ (Train 1..3-Hop -> Eval K=2..64 + Unseen 4-Hop) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    n_ent = 40
    V = n_ent + 2
    steps = 2400
    k_evals = [2, 4, 6, 8, 12, 16, 32, 64]

    # Verify O(1) backward VRAM in depth K on GeoDEQ-Contractive first!
    vram_check = {}
    for kv in (4, 16, 64):
        m_v = GeoDEQModel(
            V, n_groups=48, k_factor=2, n_heads=8, d_sphere=12, ff_expand=1.8,
            k_max=kv, k_diff_tail=2, n_bwd_neumann=3, bwd_damping=0.5,
            eps_halt=0.0, stochastic_k=False,
            ret_gate_scale_init=8.0, ret_gate_thresh_init=0.35, fp_loss_weight=0.05,
        ).to(DEVICE)
        m_v.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xv = torch.randint(0, V, (32, 64), device=DEVICE)
        lg, eq = m_v(xv, n_loops=kv)
        (lg.pow(2).mean() + eq).backward()
        vram_check[f"K={kv}_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        del m_v, xv, lg, eq
        torch.cuda.empty_cache()
    print(f"  O(1) VRAM check: {vram_check}", flush=True)
    assert abs(vram_check["K=64_mb"] - vram_check["K=4_mb"]) < 1.0, f"VRAM grew with K: {vram_check}"

    specs = [
        (
            "GeoSphere-k2(3L)",
            lambda: GeoSphereDelta(V, 48, 2, 8, d_sphere=12, n_layers=3, ff_expand=1.55, chunk_size=32),
            False,
        ),
        (
            "GeoDEQ-Contractive(1..3h)",
            lambda: GeoDEQModel(
                V, n_groups=48, k_factor=2, n_heads=8, d_sphere=12, ff_expand=1.8,
                k_max=10, k_diff_tail=2, n_bwd_neumann=3, bwd_damping=0.5,
                eps_halt=0.05, stochastic_k=True,
                ret_gate_scale_init=8.0, ret_gate_thresh_init=0.35, fp_loss_weight=0.05,
            ),
            True,
        ),
    ]

    probes = [
        ("2hop_1x_6ch", 6, (2,)),
        ("2hop_2x_10ch", 10, (2,)),
        ("3hop_1x_6ch", 6, (3,)),
        ("3hop_2x_10ch", 10, (3,)),
        ("4hop_unseen_6ch", 6, (4,)),
    ]

    res = {"o1_vram_check": vram_check, "models": {}}
    for name, ctor, is_deq in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
        for step in range(steps):
            xs, ys, msk = sample_multihop_chain_batch(48, 6, (1, 2, 3), n_ent, g, shuffle_edges=True)
            xs, ys, msk = xs.to(DEVICE), ys.to(DEVICE), msk.to(DEVICE)
            lg, eq = model(xs)
            ce = F.cross_entropy(lg[msk], ys[msk])
            loss = ce + eq
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 600 == 0:
                print(f"    [{name}] step {step+1}/{steps} ce={ce.item():.4f} eq={eq.detach().item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

        def ev_probe(n_ch, hops_t, k_val=None, halt_eps=0.0):
            model.eval()
            gg = torch.Generator().manual_seed(9000 + n_ch * 10 + hops_t[0])
            corr, tot = 0, 0
            hsteps = []
            with torch.no_grad():
                for _ in range(10):
                    xs, ys, msk = sample_multihop_chain_batch(48, n_ch, hops_t, n_ent, gg, shuffle_edges=True)
                    xs, ys, msk = xs.to(DEVICE), ys.to(DEVICE), msk.to(DEVICE)
                    if is_deq:
                        lg, _ = model(xs, n_loops=k_val, eps_halt=halt_eps)
                        hsteps.append(model.last_halt_steps)
                    else:
                        lg, _ = model(xs)
                    corr += (lg[msk].argmax(-1) == ys[msk]).sum().item()
                    tot += ys[msk].numel()
            return round(100.0 * corr / tot, 2), (round(sum(hsteps) / len(hsteps), 2) if hsteps else None)

        evals = {}
        for pname, n_ch, hops_t in probes:
            if not is_deq:
                acc, _ = ev_probe(n_ch, hops_t)
                evals[pname] = {"fixed": acc}
                print(f"  [{name:25s}] {pname:16s}: {acc:5.2f}%", flush=True)
            else:
                by_k = {}
                for kv in k_evals:
                    acc_nh, _ = ev_probe(n_ch, hops_t, k_val=kv, halt_eps=0.0)
                    acc_h, hs = ev_probe(n_ch, hops_t, k_val=kv, halt_eps=0.05)
                    by_k[f"K={kv}"] = {"nohalt": acc_nh, "halt": acc_h, "mean_steps": hs}
                evals[pname] = by_k
                line = " | ".join(f"K{kv}={by_k[f'K={kv}']['halt']:.1f}%(nh={by_k[f'K={kv}']['nohalt']:.1f}%)" for kv in (2, 4, 8, 16, 64))
                print(f"  [{name:25s}] {pname:16s}: {line}", flush=True)

        q4_2h = eval_q4_0_ls(model, lambda m: ev_probe(6, (2,), k_val=8 if is_deq else None, halt_eps=0.05)[0], block_size=32)
        res["models"][name] = {"params": n_params, "sec": round(el, 1), "q4ls_2hop_1x": round(q4_2h, 2), "evals": evals}
        del model, opt, sched
        torch.cuda.empty_cache()

    return res


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    out = {
        "part4a1_a5_qat4": run_part4a1_a5_qat4(),
        "part4a2_contractive_geodeq": run_part4a2_contractive_geodeq(),
    }
    Path("results_v10_track4a.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v10_track4a.json", flush=True)


if __name__ == "__main__":
    main()
