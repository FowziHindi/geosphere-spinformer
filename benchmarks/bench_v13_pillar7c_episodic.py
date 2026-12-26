"""Phase 7 Pillar 7C Benchmark: Delta-Episodic (WY-Innovation Surprise + Key-Supersession + MinMax Index).

  - Part 7C.1A: Sparse-Needle Overwrite MQAR (KV pairs & overwrites embedded inside filler tokens so
                signal density matches 12.5% episodic budget: ep_chunk=8, ep_k_slots=1).
                Controls: TrueDense-k1, Asym-SwiGLU, Delta-Episodic(Random-12.5%),
                Delta-Episodic(WY-Surprise 12.5%), Full-100% Causal Attention (2L GPT).
  - Part 7C.1B: Standard Dense Overwrite MQAR (both 12.5% k=1/8 and 25% k=2/8 vs Random controls)
                honestly measuring the Pigeonhole density tradeoff.
  - Part 7C.1C: 16K (T=16,384) 50-Needle + 15-Overwrite Streaming Recall Probe using MinMaxEpisodicIndex
                branch-and-bound pruning on CPU (exact % blocks pruned + ms/query).
  - Part 7C.2:  8.2M Byte LM (d=384, H=8, 6L, ep_layers=(2,5), ep_chunk=16, ep_k_slots=2 = 12.5%,
                Muon 0.003, 1,200 steps, seed=42) vs TD384-FP32 + eval-time Random-12.5% ablation + 16K val bpb.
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
from asymmetric_delta import AsymmetricLiftDeltaNet
from bench import DEVICE, eval_bpb, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from episodic_delta import EpisodicDeltaNet
from gpu_watchdog import wait_until_healthy
from hadamard_quant import HadamardTrueDenseLM
from models import StandardGPT, count_params
from muon_opt import MuonAdamW
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def sample_sparse_needle_mqar_batch(
    batch_size: int,
    n_unique: int,
    n_overwrites: int,
    n_queries: int,
    filler_per_write: int = 14,
    n_keys: int = 128,
    n_vals: int = 32,
    rng: torch.Generator | None = None,
):
    """Embed (key, val) needles inside filler tokens (~12.5% signal density when filler_per_write=14).

    Total write section length = (n_unique + n_overwrites) * (2 + filler_per_write).
    """
    assert n_unique <= n_keys and n_overwrites <= n_unique and n_queries <= n_unique
    val_off = n_keys
    Q_TOK = n_keys + n_vals
    FILL_START = Q_TOK + 1
    N_FILL = 32
    stride = 2 + filler_per_write
    n_writes = n_unique + n_overwrites
    write_len = n_writes * stride
    T = write_len + 2 * n_queries

    xs = torch.randint(FILL_START, FILL_START + N_FILL, (batch_size, T), generator=rng)
    q_pos = torch.zeros(batch_size, n_queries, dtype=torch.long)
    targets = torch.zeros(batch_size, n_queries, dtype=torch.long)
    is_ow = torch.zeros(batch_size, n_queries, dtype=torch.bool)

    for b in range(batch_size):
        keys = torch.randperm(n_keys, generator=rng)[:n_unique]
        v_old = torch.randint(0, n_vals, (n_unique,), generator=rng) + val_off
        ow_idx = torch.randperm(n_unique, generator=rng)[:n_overwrites]
        ow_set = set(ow_idx.tolist())
        delta = torch.randint(1, n_vals, (n_overwrites,), generator=rng)
        v_new = ((v_old[ow_idx] - val_off + delta) % n_vals) + val_off

        latest = {int(keys[i]): int(v_old[i]) for i in range(n_unique)}
        events = [(int(keys[i]), int(v_old[i])) for i in range(n_unique)]
        for j, idx_i in enumerate(ow_idx.tolist()):
            k_i = int(keys[idx_i])
            vn = int(v_new[j])
            first_pos = next(p for p, (kk, _) in enumerate(events) if kk == k_i)
            ins = int(torch.randint(first_pos + 1, len(events) + 1, (1,), generator=rng).item())
            events.insert(ins, (k_i, vn))
            latest[k_i] = vn

        for p, (kk, vv) in enumerate(events):
            jitter = int(torch.randint(0, max(filler_per_write - 1, 1), (1,), generator=rng).item())
            pos = p * stride + jitter
            xs[b, pos] = kk
            xs[b, pos + 1] = vv

        n_q_ow = min(n_overwrites, n_queries // 2)
        n_q_single = n_queries - n_q_ow
        single_idx = [i for i in range(n_unique) if i not in ow_set]
        q_ow = ow_idx[torch.randperm(n_overwrites, generator=rng)[:n_q_ow]].tolist()
        q_sg = [single_idx[i] for i in torch.randperm(len(single_idx), generator=rng)[:n_q_single].tolist()]
        q_chosen = q_ow + q_sg
        perm_q = torch.randperm(n_queries, generator=rng).tolist()
        for qi, pi in enumerate(perm_q):
            idx_i = q_chosen[pi]
            k_i = int(keys[idx_i])
            xs[b, write_len + 2 * qi] = Q_TOK
            xs[b, write_len + 2 * qi + 1] = k_i
            q_pos[b, qi] = write_len + 2 * qi + 1
            targets[b, qi] = latest[k_i]
            is_ow[b, qi] = idx_i in ow_set
    return xs, q_pos, targets, is_ow


def _tune_dff(ctor_fn, target: int, lo: int, hi: int, step: int = 16) -> int:
    best_ff, best_diff = lo, 10**12
    for ff in range(lo, hi + 1, step):
        d = abs(count_params(ctor_fn(ff)) - target)
        if d < best_diff:
            best_diff = d
            best_ff = ff
    return best_ff


def _run_mqar_generic(name: str, ctor, sampler_fn, V: int, train_cfg: tuple, eval_cfgs: list, steps: int = 1600, seed: int = 42, return_model: bool = False):
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    set_seed(seed)
    model = ctor(V).to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        xs, qp, tgt, _ = sampler_fn(48, *train_cfg, g)
        xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
        lg = model(xs)[0]
        bi = torch.arange(48, device=DEVICE).unsqueeze(1).expand_as(qp)
        loss = F.cross_entropy(lg[bi, qp].reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 800 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    el = time.perf_counter() - t0

    def ev_one(cfg_args):
        model.eval()
        gg = torch.Generator().manual_seed(5000 + cfg_args[0])
        corr, tot, ow_c, ow_t = 0, 0, 0, 0
        with torch.no_grad():
            for _ in range(8):
                xs, qp, tgt, is_ow = sampler_fn(32, *cfg_args, gg)
                xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                lg = model(xs)[0]
                bi = torch.arange(32, device=DEVICE).unsqueeze(1).expand_as(qp)
                hit = lg[bi, qp].argmax(-1) == tgt
                corr += hit.sum().item(); tot += tgt.numel()
                ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
        return round(100.0 * corr / tot, 2), round(100.0 * ow_c / max(ow_t, 1), 2)

    row = {"params": n_params, "sec": round(el, 1)}
    for label, cfg_args in eval_cfgs:
        ac, ow = ev_one(cfg_args)
        row[f"acc_{label}"] = ac
        row[f"ow_{label}"] = ow
    row["q4ls_4x"] = round(eval_q4_0_ls(model, lambda m: ev_one(eval_cfgs[2][1])[0], block_size=32), 2)
    if hasattr(model, "ep_gates"):
        row["ep_gates"] = model.ep_gates()

    print(
        f"  {name:30s} | {n_params:6d}p | 1x={row['acc_1x']:5.1f}% | 2x={row['acc_2x']:5.1f}% | "
        f"4x={row['acc_4x']:5.1f}%(ow={row['ow_4x']:4.1f}%) | 8x={row['acc_8x']:5.1f}%(ow={row['ow_8x']:4.1f}%) | "
        f"Q4@4x={row['q4ls_4x']:5.1f}% ({el:.1f}s)",
        flush=True,
    )
    if return_model:
        return row, model.cpu()
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part7c1_mqar_and_16k() -> tuple[dict, dict, dict]:
    print("\n=== Pillar 7C.1A: Sparse-Needle Overwrite MQAR (12.5% Signal Density, ep_chunk=8, k=1) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    n_keys, n_vals = 128, 32
    V_sp = n_keys + n_vals + 1 + 32  # 193
    target = 126_000
    td_ff = _tune_dff(lambda ff: HadamardTrueDenseLM(V_sp, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16), target, 64, 320, 32)
    as_ff = _tune_dff(lambda ff: AsymmetricLiftDeltaNet(V_sp, d_model=64, n_heads=8, n_layers=2, lift_type="swiglu", lift_mult=3, ff_expand=ff/64.0, chunk_size=16), target, 64, 256, 8)
    ep_ff = _tune_dff(lambda ff: EpisodicDeltaNet(V_sp, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1), target, 32, 256, 16)

    sp_train = (8, 4, 6, 14)
    sp_evals = [("1x", (8, 4, 6, 14)), ("2x", (16, 8, 12, 14)), ("4x", (32, 16, 20, 14)), ("8x", (64, 32, 32, 14))]
    sp_res = {}
    sp_td_row, td_cpu = _run_mqar_generic(
        "TrueDense-k1(Sparse)",
        lambda v: HadamardTrueDenseLM(v, d_model=64, n_heads=8, n_layers=2, d_ff=td_ff, chunk_size=16),
        lambda bs, nu, now, nq, fp, rng: sample_sparse_needle_mqar_batch(bs, nu, now, nq, fp, n_keys, n_vals, rng),
        V_sp, sp_train, sp_evals, return_model=True,
    )
    sp_res["TrueDense-k1"] = sp_td_row
    sp_res["Asym-SwiGLU"] = _run_mqar_generic(
        "Asym-SwiGLU(Sparse)",
        lambda v: AsymmetricLiftDeltaNet(v, d_model=64, n_heads=8, n_layers=2, lift_type="swiglu", lift_mult=3, ff_expand=as_ff/64.0, chunk_size=16),
        lambda bs, nu, now, nq, fp, rng: sample_sparse_needle_mqar_batch(bs, nu, now, nq, fp, n_keys, n_vals, rng),
        V_sp, sp_train, sp_evals,
    )
    ep_rand_row, ep_rand_cpu = _run_mqar_generic(
        "Delta-Episodic(Random-12.5%)",
        lambda v: EpisodicDeltaNet(v, d_model=64, n_heads=8, n_layers=2, d_ff=ep_ff, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1, routing_mode="random"),
        lambda bs, nu, now, nq, fp, rng: sample_sparse_needle_mqar_batch(bs, nu, now, nq, fp, n_keys, n_vals, rng),
        V_sp, sp_train, sp_evals, return_model=True,
    )
    sp_res["Delta-Episodic(Random-12.5%)"] = ep_rand_row
    ep_wy_row, ep_wy_cpu = _run_mqar_generic(
        "Delta-Episodic(WY-12.5%)",
        lambda v: EpisodicDeltaNet(v, d_model=64, n_heads=8, n_layers=2, d_ff=ep_ff, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1, routing_mode="wy_surprise"),
        lambda bs, nu, now, nq, fp, rng: sample_sparse_needle_mqar_batch(bs, nu, now, nq, fp, n_keys, n_vals, rng),
        V_sp, sp_train, sp_evals, return_model=True,
    )
    sp_res["Delta-Episodic(WY-12.5%)"] = ep_wy_row
    gpt_mult = min((3.0, 3.5, 4.0, 4.5, 5.0, 5.5), key=lambda fm: abs(count_params(StandardGPT(V_sp, d_model=64, n_heads=4, n_layers=2, ff_mult=fm)) - target))
    sp_res["Full-100%-Attn(2L-GPT)"] = _run_mqar_generic(
        "Full-100%-Attn(2L-GPT)",
        lambda v: StandardGPT(v, d_model=64, n_heads=4, n_layers=2, ff_mult=gpt_mult),
        lambda bs, nu, now, nq, fp, rng: sample_sparse_needle_mqar_batch(bs, nu, now, nq, fp, n_keys, n_vals, rng),
        V_sp, sp_train, sp_evals,
    )

    print("\n=== Pillar 7C.1C: 16K 50-Needle + 15-Overwrite Streaming Recall Probe (MinMaxEpisodicIndex on CPU) ===", flush=True)
    needle_res = {}
    # Build 1 single deterministic 16K episode (50 unique keys + 15 overwrites embedded in ~16,250 filler tokens)
    rng_n = torch.Generator().manual_seed(16384)
    n_u, n_ow, n_q = 50, 15, 50
    filler_pw = 248  # 65 * 250 = 16,250 + 100 query tokens = 16,350 tokens (~16K!)
    xs_n, qp_n, tgt_n, ow_n = sample_sparse_needle_mqar_batch(1, n_u, n_ow, n_q, filler_pw, n_keys, n_vals, rng_n)
    q_pos_list = qp_n[0].tolist()
    q_tgt_map = {q_pos_list[i]: (int(tgt_n[0, i]), bool(ow_n[0, i])) for i in range(n_q)}
    seq_len = xs_n.shape[1]

    # 1. TrueDense-k1 baseline at 16K (parallel chunked on GPU is exact and instant!)
    td_gpu = td_cpu.to(DEVICE).eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        lg_td = td_gpu(xs_n.to(DEVICE))[0][0]
        dt_td = (time.perf_counter() - t0) * 1000.0
        hit_td = [int(lg_td[p].argmax()) == q_tgt_map[p][0] for p in q_pos_list]
        ow_td = [h for p, h in zip(q_pos_list, hit_td) if q_tgt_map[p][1]]
    needle_res["TrueDense-k1"] = {
        "seq_len": seq_len, "acc": round(100.0 * sum(hit_td) / len(hit_td), 2),
        "ow_acc": round(100.0 * sum(ow_td) / max(len(ow_td), 1), 2),
        "total_ms": round(dt_td, 1),
    }
    del td_gpu, td_cpu
    torch.cuda.empty_cache()

    # 2. Streaming MinMaxEpisodicIndex on CPU for Random-12.5% and WY-12.5%
    for label, mdl in (("Delta-Episodic(Random-12.5%)", ep_rand_cpu), ("Delta-Episodic(WY-12.5%+MinMax)", ep_wy_cpu)):
        mdl.eval()
        st = mdl.init_stream_state(torch.device("cpu"), dtype=torch.float32, index_block_size=16)
        hits, ow_hits = [], []
        q_ms_sum = 0.0
        with torch.no_grad():
            for t in range(seq_len):
                is_q = t in q_tgt_map
                tq0 = time.perf_counter() if is_q else 0.0
                lg_t, st = mdl.step_stream_single(xs_n[:, t], st, use_pruning=True)
                if is_q:
                    q_ms_sum += (time.perf_counter() - tq0) * 1000.0
                    ok = int(lg_t[0].argmax()) == q_tgt_map[t][0]
                    hits.append(ok)
                    if q_tgt_map[t][1]:
                        ow_hits.append(ok)
        ev_b = sum(s[2]["blocks_eval"] for s in st if s[2] is not None)
        tot_b = sum(s[2]["blocks_total"] for s in st if s[2] is not None)
        pruned_pct = 100.0 * (1.0 - ev_b / max(tot_b, 1))
        needle_res[label] = {
            "seq_len": seq_len,
            "acc": round(100.0 * sum(hits) / len(hits), 2),
            "ow_acc": round(100.0 * sum(ow_hits) / max(len(ow_hits), 1), 2),
            "blocks_pruned_pct": round(pruned_pct, 2),
            "ms_per_query": round(q_ms_sum / len(hits), 2),
            "slots_per_layer": st[0][2]["index"].total_slots,
        }
        print(
            f"  16K {label:32s} | acc={needle_res[label]['acc']:5.1f}% | ow={needle_res[label]['ow_acc']:5.1f}% | "
            f"pruned={pruned_pct:5.1f}% | {needle_res[label]['ms_per_query']:.2f} ms/q",
            flush=True,
        )
    print(f"  16K TrueDense-k1                     | acc={needle_res['TrueDense-k1']['acc']:5.1f}% | ow={needle_res['TrueDense-k1']['ow_acc']:5.1f}%", flush=True)
    del ep_rand_cpu, ep_wy_cpu

    print("\n=== Pillar 7C.1B: Standard Dense Overwrite MQAR (12.5% vs 25% Pigeonhole Density Check) ===", flush=True)
    V_dn = n_keys + n_vals + 1
    dn_train = (12, 6, 8)
    dn_evals = [("1x", (12, 6, 8)), ("2x", (24, 12, 16)), ("4x", (48, 24, 32)), ("8x", (96, 48, 64))]
    dn_res = {}
    for ks, pct in ((1, "12.5%"), (2, "25%")):
        for mode in ("random", "wy_surprise"):
            nm = f"Dense-Ep({mode},{pct})"
            dn_res[nm] = _run_mqar_generic(
                nm,
                lambda v, _k=ks, _m=mode: EpisodicDeltaNet(v, d_model=64, n_heads=8, n_layers=2, d_ff=ep_ff, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=_k, routing_mode=_m),
                lambda bs, nu, now, nq, rng: sample_overwrite_mqar_batch(bs, nu, now, nq, n_keys, n_vals, rng),
                V_dn, dn_train, dn_evals,
            )
    return sp_res, dn_res, needle_res


def run_part7c2_8m_lm(steps: int = 1200, seed: int = 42) -> dict:
    print("\n=== Pillar 7C.2: 8.2M Byte LM (Delta-Episodic ep_layers=(2,5), 12.5%, Muon 0.003) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    V, T1, T4, T8, T16, micro_bs, grad_accum = 256, 256, 1024, 2048, 16384, 8, 2
    max_start = len(tr_data) - T1 - 1

    d_ff = _tune_dff(lambda ff: EpisodicDeltaNet(V, d_model=384, n_heads=8, n_layers=6, d_ff=ff, chunk_size=64, ep_layers=(2, 5), ep_chunk=16, ep_k_slots=2), 8_211_424, 320, 576, 32)
    set_seed(seed)
    model = EpisodicDeltaNet(
        V, d_model=384, n_heads=8, n_layers=6, d_ff=d_ff, chunk_size=64,
        ep_layers=(2, 5), ep_chunk=16, ep_k_slots=2, routing_mode="wy_surprise",
    ).to(DEVICE)
    n_params = count_params(model)
    print(f"  Delta-Episodic-8.2M config: d=384, H=8, 6L, d_ff={d_ff}, ep=(2,5), params={n_params}", flush=True)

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
            print(f"    [Episodic-8.2M] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    # Fixed-seed matched-window comparison: WY-Surprise vs Random-12.5% on identical val batches
    model.set_routing_mode("wy_surprise")
    set_seed(12345)
    wy_recheck_4x = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    wy_recheck_8x = round(eval_bpb(model, va_data, T8, n_batches=8, batch_size=2), 4)
    model.set_routing_mode("random")
    set_seed(12345)
    rand_ablation_4x = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    rand_ablation_8x = round(eval_bpb(model, va_data, T8, n_batches=8, batch_size=2), 4)
    model.set_routing_mode("wy_surprise")
    rand_4x, rand_8x = rand_ablation_4x, rand_ablation_8x
    b16k = None
    try:
        # Quick 16K check with bs=1 on va_data if available (note chunked _episodic_read does M=2048 -> 16MB/head)
        b16k = round(eval_bpb(model, va_data, min(T16, len(va_data) - 1), n_batches=1, batch_size=1), 4)
    except Exception as e:
        b16k = f"ERR:{e}"

    p63 = json.loads(Path("results/results_v12_track63a_hadamard_q158.json").read_text(encoding="utf-8"))
    td384 = p63["models"]["TD384-FP32"]
    row = {
        "params": n_params, "d_ff": d_ff, "sec": round(el, 1), "peak_vram_gb": peak_gb,
        "ep_gates": model.ep_gates(), "wy_recheck_4x": wy_recheck_4x, "wy_recheck_8x": wy_recheck_8x,
        "rand_ablation_4x": rand_4x, "rand_ablation_8x": rand_8x,
        "bpb_16k": b16k, **metrics,
    }
    print(
        f"  Delta-Episodic-8.2M | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | 1x={metrics['bpb_1x_256']:.4f} | "
        f"4x={metrics['bpb_4x_1024']:.4f}(rand={rand_4x:.4f}) | 8x={metrics['bpb_8x_2048']:.4f}(rand={rand_8x:.4f}) | "
        f"16K={b16k} | Q4={metrics['q4_4x']:.4f} | Q2={metrics['q2_4x']:.4f} | g={row['ep_gates']} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return {"Delta-Episodic-8.2M": row, "TD384-FP32(Phase6_ref)": {"sec": td384["sec"], "peak_vram_gb": td384["peak_vram_gb"], **td384["master"]}}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    sp, dn, nd = run_part7c1_mqar_and_16k()
    lm = run_part7c2_8m_lm()

    wy_sp = sp["Delta-Episodic(WY-12.5%)"]
    rn_sp = sp["Delta-Episodic(Random-12.5%)"]
    nd_wy = nd["Delta-Episodic(WY-12.5%+MinMax)"]
    lm_ep = lm["Delta-Episodic-8.2M"]

    gates = {
        "sparse_mqar_4x_ge_85": wy_sp["acc_4x"] >= 85.0,
        "sparse_mqar_8x_ge_75": wy_sp["acc_8x"] >= 75.0,
        "beats_random_4x_pp": round(wy_sp["acc_4x"] - rn_sp["acc_4x"], 2),
        "beats_random_8x_pp": round(wy_sp["acc_8x"] - rn_sp["acc_8x"], 2),
        "beats_random_ge_30pp": (wy_sp["acc_4x"] - rn_sp["acc_4x"] >= 30.0) and (wy_sp["acc_8x"] - rn_sp["acc_8x"] >= 30.0),
        "needle_16k_acc": nd_wy["acc"],
        "needle_16k_ge_80": nd_wy["acc"] >= 80.0,
        "lm_8x_le_1.015": lm_ep["bpb_8x_2048"] <= 1.015,
    }
    out = {"part7c1a_sparse_mqar": sp, "part7c1b_dense_mqar": dn, "part7c1c_16k_needles": nd, "part7c2_8m_lm": lm, "kill_gates": gates}
    Path("results/results_v13_pillar7c_episodic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v13_pillar7c_episodic.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
