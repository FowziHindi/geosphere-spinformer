"""Phase 7 Pillar 7A Benchmark: Self-Referential Picard-DeltaNet.

  - Part 7A.1: Stateful Register Execution (SET / ADD / COPY / IF-WRITE, N_reg=8, mod 16, 2L ~125K, 2,000 steps).
               Tests single-layer state-conditioned read-modify-write at 1x (16 instr), 2x (32), 4x (64) + Q4@2x.
               Controls: TrueDense-k1 (2L), StandardGPT (2L RoPE), Picard (P=1), Picard (P=2).
               Evaluates Picard in BOTH parallel Chunk-Picard mode AND exact 1-pass streaming mode.
  - Part 7A.2: Overwrite MQAR (n_keys=128, n_vals=32, 2L ~125K, 1,600 steps) vs Phase 6 baselines.
  - Part 7A.3: 8.2M Byte LM on TinyStoriesV2 under Muon(0.003, a1.5e-3), 1,200 steps, seed=42 vs TD384-FP32.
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
from bench import DEVICE, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from gpu_watchdog import wait_until_healthy
from hadamard_quant import HadamardTrueDenseLM
from models import StandardGPT, count_params
from muon_opt import MuonAdamW
from picard_delta import PicardDeltaNet
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Stateful Register VM vocabulary (V = 29):
#   0=SET, 1=ADD, 2=COPY, 3=IF_WRITE | 4..11=R0..R7 | 12..27=val 0..15 | 28=QTOK
OP_SET, OP_ADD, OP_COPY, OP_IFW = 0, 1, 2, 3
REG_OFF, VAL_OFF, QTOK = 4, 12, 28
N_REG, N_VAL, VM_VOCAB = 8, 16, 29


def sample_register_vm_batch(
    batch_size: int,
    n_instr: int,
    n_queries: int,
    rng: torch.Generator,
    init_sets: int = 4,
):
    """Sample strictly causal 4-token stateful register programs + without-replacement queries.

    Returns (xs, q_pos, targets, is_dep) where is_dep==True iff the queried register was
    modified by ADD, COPY, or IF_WRITE at least once (requires reading chi_{t-1}).
    """
    assert n_queries <= N_REG and init_sets <= n_instr
    T = 4 * n_instr + 2 * n_queries
    xs = torch.zeros(batch_size, T, dtype=torch.long)
    q_pos = torch.zeros(batch_size, n_queries, dtype=torch.long)
    targets = torch.zeros(batch_size, n_queries, dtype=torch.long)
    is_dep = torch.zeros(batch_size, n_queries, dtype=torch.bool)

    for b in range(batch_size):
        regs = [0] * N_REG
        dep = [False] * N_REG
        for i in range(n_instr):
            p = 4 * i
            if i < init_sets:
                op = OP_SET
            else:
                op = int(torch.randint(0, 4, (1,), generator=rng).item())
            if op == OP_SET:
                r = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                v = int(torch.randint(0, N_VAL, (1,), generator=rng).item())
                xs[b, p : p + 4] = torch.tensor([OP_SET, REG_OFF + r, VAL_OFF + v, VAL_OFF + v])
                regs[r] = v
                dep[r] = False
            elif op == OP_ADD:
                r = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                v = int(torch.randint(1, N_VAL, (1,), generator=rng).item())
                xs[b, p : p + 4] = torch.tensor([OP_ADD, REG_OFF + r, VAL_OFF + v, VAL_OFF + v])
                regs[r] = (regs[r] + v) % N_VAL
                dep[r] = True
            elif op == OP_COPY:
                dst = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                src = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                xs[b, p : p + 4] = torch.tensor([OP_COPY, REG_OFF + dst, REG_OFF + src, VAL_OFF])
                regs[dst] = regs[src]
                dep[dst] = True
            else:
                dst = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                cond = int(torch.randint(0, N_REG, (1,), generator=rng).item())
                v = int(torch.randint(0, N_VAL, (1,), generator=rng).item())
                xs[b, p : p + 4] = torch.tensor([OP_IFW, REG_OFF + dst, REG_OFF + cond, VAL_OFF + v])
                if regs[cond] >= 8:
                    regs[dst] = v
                dep[dst] = True

        q_regs = torch.randperm(N_REG, generator=rng)[:n_queries].tolist()
        base = 4 * n_instr
        for qi, r in enumerate(q_regs):
            xs[b, base + 2 * qi] = QTOK
            xs[b, base + 2 * qi + 1] = REG_OFF + r
            q_pos[b, qi] = base + 2 * qi + 1
            targets[b, qi] = VAL_OFF + regs[r]
            is_dep[b, qi] = dep[r]
    return xs, q_pos, targets, is_dep


def _tune_dff(ctor_fn, target: int, lo: int, hi: int, step: int = 16) -> int:
    best_ff, best_diff = lo, 10**12
    for ff in range(lo, hi + 1, step):
        d = abs(count_params(ctor_fn(ff)) - target)
        if d < best_diff:
            best_diff = d
            best_ff = ff
    return best_ff


def _eval_vm(model, n_instr: int, n_queries: int, seed_off: int, use_stream: bool = False) -> tuple[float, float, float]:
    model.eval()
    gg = torch.Generator().manual_seed(7000 + seed_off)
    corr, tot, dc, dt, sc, st = 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        n_batches = 4 if use_stream else 10
        bs = 32 if use_stream else 48
        for _ in range(n_batches):
            xs, qp, tgt, dep = sample_register_vm_batch(bs, n_instr, n_queries, gg)
            xs, qp, tgt, dep = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), dep.to(DEVICE)
            lg = model.forward_exact_stream(xs) if use_stream else model(xs)[0]
            bi = torch.arange(bs, device=DEVICE).unsqueeze(1).expand_as(qp)
            hit = lg[bi, qp].argmax(-1) == tgt
            corr += hit.sum().item()
            tot += tgt.numel()
            dc += hit[dep].sum().item()
            dt += dep.sum().item()
            sc += hit[~dep].sum().item()
            st += (~dep).sum().item()
    return 100.0 * corr / tot, 100.0 * dc / max(dt, 1), 100.0 * sc / max(st, 1)


def _train_vm_one(name: str, ctor, steps: int = 2000, seed: int = 42, is_picard: bool = False) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    set_seed(seed)
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        ni = int(torch.randint(8, 17, (1,), generator=g).item())
        xs, qp, tgt, _ = sample_register_vm_batch(64, ni, 4, g)
        xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
        lg, _ = model(xs)
        bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
        loss = F.cross_entropy(lg[bi, qp].reshape(-1, VM_VOCAB), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = loss.item()
        if (step + 1) % 500 == 0:
            print(f"    [{name}] step {step+1}/{steps} loss={last_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    el = time.perf_counter() - t0

    a1, d1, s1 = _eval_vm(model, 16, 4, 16)
    a2, d2, s2 = _eval_vm(model, 32, 6, 32)
    a4, d4, s4 = _eval_vm(model, 64, 8, 64)
    q4_2 = eval_q4_0_ls(model, lambda m: _eval_vm(m, 32, 6, 32)[0], block_size=32)

    row = {
        "params": n_params, "sec": round(el, 1), "last_loss": round(last_loss, 4),
        "acc_1x": round(a1, 2), "dep_1x": round(d1, 2), "set_1x": round(s1, 2),
        "acc_2x": round(a2, 2), "dep_2x": round(d2, 2), "set_2x": round(s2, 2),
        "acc_4x": round(a4, 2), "dep_4x": round(d4, 2), "set_4x": round(s4, 2),
        "q4ls_2x": round(q4_2, 2),
    }
    if is_picard:
        sa1, sd1, _ = _eval_vm(model, 16, 4, 16, use_stream=True)
        sa2, sd2, _ = _eval_vm(model, 32, 6, 32, use_stream=True)
        sa4, sd4, _ = _eval_vm(model, 64, 8, 64, use_stream=True)
        row["stream_exact"] = {
            "acc_1x": round(sa1, 2), "dep_1x": round(sd1, 2),
            "acc_2x": round(sa2, 2), "dep_2x": round(sd2, 2),
            "acc_4x": round(sa4, 2), "dep_4x": round(sd4, 2),
        }
        row["fb_gains"] = model.feedback_gains()
    print(
        f"  {name:24s} | {n_params:6d}p | 1x={a1:5.1f}%(dep={d1:4.1f}%) | 2x={a2:5.1f}%(dep={d2:4.1f}%) | "
        f"4x={a4:5.1f}%(dep={d4:4.1f}%) | Q4@2x={q4_2:5.1f}% ({el:.1f}s)",
        flush=True,
    )
    if is_picard:
        print(
            f"    -> exact stream: 1x={sa1:5.1f}% | 2x={sa2:5.1f}% | 4x={sa4:5.1f}% | fb_gains={row['fb_gains']}",
            flush=True,
        )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part7a1_register_vm() -> dict:
    print("\n=== Pillar 7A.1: Stateful Register Execution (SET/ADD/COPY/IF-WRITE, 2L ~125K, 2,000 steps) ===", flush=True)
    deltaspin.USE_TRITON_WY = True
    target = 124_000
    td_ff = _tune_dff(lambda ff: HadamardTrueDenseLM(VM_VOCAB, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16), target, 64, 320, 32)
    pc_ff = _tune_dff(lambda ff: PicardDeltaNet(VM_VOCAB, d_model=64, n_heads=8, n_layers=2, d_ff=ff, d_fb=32, chunk_size=16, n_picard=2, max_fb_gain=0.8, init_fb_gain=0.20, v_fb_scale=2.0), target, 64, 320, 16)
    gpt_mult = min((3.0, 3.5, 4.0, 4.5, 5.0, 5.5), key=lambda fm: abs(count_params(StandardGPT(VM_VOCAB, d_model=64, n_heads=4, n_layers=2, ff_mult=fm)) - target))
    res = {}
    res["TrueDense-k1(2L)"] = _train_vm_one(
        "TrueDense-k1(2L)",
        lambda: HadamardTrueDenseLM(VM_VOCAB, d_model=64, n_heads=8, n_layers=2, d_ff=td_ff, chunk_size=16),
    )
    res["StandardGPT(2L-RoPE)"] = _train_vm_one(
        "StandardGPT(2L-RoPE)",
        lambda: StandardGPT(VM_VOCAB, d_model=64, n_heads=4, n_layers=2, ff_mult=gpt_mult),
    )
    res["Picard-DeltaNet(P=1)"] = _train_vm_one(
        "Picard-DeltaNet(P=1)",
        lambda: PicardDeltaNet(VM_VOCAB, d_model=64, n_heads=8, n_layers=2, d_ff=pc_ff, d_fb=32, chunk_size=16, n_picard=1, max_fb_gain=0.8, init_fb_gain=0.20, v_fb_scale=2.0),
        is_picard=True,
    )
    res["Picard-DeltaNet(P=2)"] = _train_vm_one(
        "Picard-DeltaNet(P=2)",
        lambda: PicardDeltaNet(VM_VOCAB, d_model=64, n_heads=8, n_layers=2, d_ff=pc_ff, d_fb=32, chunk_size=16, n_picard=2, max_fb_gain=0.8, init_fb_gain=0.20, v_fb_scale=2.0),
        is_picard=True,
    )
    return res


def run_part7a2_mqar(steps: int = 1600, seed: int = 42) -> dict:
    print("\n=== Pillar 7A.2: Overwrite MQAR (n_keys=128, n_vals=32, 2L ~125K, 1,600 steps) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    n_keys, n_vals = 128, 32
    V = n_keys + n_vals + 1
    pc_ff = _tune_dff(lambda ff: PicardDeltaNet(V, d_model=64, n_heads=8, n_layers=2, d_ff=ff, d_fb=32, chunk_size=16, n_picard=2, max_fb_gain=0.8, init_fb_gain=0.20, v_fb_scale=2.0), 124_000, 32, 256, 16)
    set_seed(seed)
    model = PicardDeltaNet(V, d_model=64, n_heads=8, n_layers=2, d_ff=pc_ff, d_fb=32, chunk_size=16, n_picard=2, max_fb_gain=0.8, init_fb_gain=0.20, v_fb_scale=2.0).to(DEVICE)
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
            print(f"    [Picard-MQAR] step {step+1}/{steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    el = time.perf_counter() - t0

    def ev_ow(nu, now, nq, use_stream=False):
        model.eval()
        gg = torch.Generator().manual_seed(4000 + nu)
        corr, tot, ow_c, ow_t = 0, 0, 0, 0
        nb = 3 if use_stream else 12
        bs = 24 if use_stream else 48
        with torch.no_grad():
            for _ in range(nb):
                xs, qp, tgt, is_ow = sample_overwrite_mqar_batch(bs, nu, now, nq, n_keys=n_keys, n_vals=n_vals, rng=gg)
                xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                lg = model.forward_exact_stream(xs) if use_stream else model(xs)[0]
                bi = torch.arange(bs, device=DEVICE).unsqueeze(1).expand_as(qp)
                hit = lg[bi, qp].argmax(-1) == tgt
                corr += hit.sum().item(); tot += tgt.numel()
                ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
        return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

    a1, ow1 = ev_ow(12, 6, 8)
    a2, ow2 = ev_ow(24, 12, 16)
    a4, ow4 = ev_ow(48, 24, 32)
    a6, ow6 = ev_ow(72, 36, 48)
    a8, ow8 = ev_ow(96, 48, 64)
    sa4, sow4 = ev_ow(48, 24, 32, use_stream=True)
    aq4 = eval_q4_0_ls(model, lambda m: ev_ow(48, 24, 32)[0], block_size=32)

    p6 = json.loads(Path("results/results_v12_track61_62_fastmem.json").read_text(encoding="utf-8"))
    td_ref = p6["part_a_mqar"]["TrueDense-k1(baseline)"]
    asym_ref = p6["part_a_mqar"]["Asym-SwiGLU(Dk=3xDv=24)"]
    row = {
        "params": n_params, "sec": round(el, 1),
        "acc_1x": round(a1, 2), "ow_1x": round(ow1, 2),
        "acc_2x": round(a2, 2), "ow_2x": round(ow2, 2),
        "acc_4x": round(a4, 2), "ow_4x": round(ow4, 2),
        "acc_6x": round(a6, 2), "ow_6x": round(ow6, 2),
        "acc_8x": round(a8, 2), "ow_8x": round(ow8, 2),
        "stream_4x": round(sa4, 2), "stream_ow_4x": round(sow4, 2),
        "q4ls_4x": round(aq4, 2), "fb_gains": model.feedback_gains(),
    }
    print(
        f"  Picard-DeltaNet(P=2) | {n_params:6d}p | 1x={a1:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%, stream={sa4:4.1f}%) | "
        f"8x={a8:5.1f}%(ow={ow8:4.1f}%) | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return {
        "Picard-DeltaNet(P=2)": row,
        "TrueDense-k1(Phase6_ref)": td_ref,
        "Asym-SwiGLU(Phase6_ref)": asym_ref,
    }


def run_part7a3_8m_lm(steps: int = 1200, seed: int = 42) -> dict:
    print("\n=== Pillar 7A.3: 8.2M Byte LM (Picard-DeltaNet P=2, Muon 0.003, 1,200 steps) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    tr_data, va_data, _ = load_tinystories_split()
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    d_ff = _tune_dff(lambda ff: PicardDeltaNet(V, d_model=384, n_heads=8, n_layers=6, d_ff=ff, d_fb=192, chunk_size=64, n_picard=2, max_fb_gain=0.5, init_fb_gain=0.10), 8_211_424, 128, 512, 32)
    set_seed(seed)
    model = PicardDeltaNet(V, d_model=384, n_heads=8, n_layers=6, d_ff=d_ff, d_fb=192, chunk_size=64, n_picard=2, max_fb_gain=0.5, init_fb_gain=0.10).to(DEVICE)
    n_params = count_params(model)
    print(f"  Picard-8.2M config: d=384, H=8, 6L, d_ff={d_ff}, d_fb=192, params={n_params}", flush=True)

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
            print(f"    [Picard-8.2M] step {step+1}/{steps} loss={loss_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    # Also evaluate P=0 vs P=1 vs P=2 test-time ablation on the same trained weights
    from bench import eval_bpb
    p_sweep = {}
    model.eval()
    for pv in (0, 1, 2):
        for blk in model.blocks:
            blk.n_picard = pv
        p_sweep[f"P={pv}_4x"] = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    for blk in model.blocks:
        blk.n_picard = 2

    p63 = json.loads(Path("results/results_v12_track63a_hadamard_q158.json").read_text(encoding="utf-8"))
    td384 = p63["models"]["TD384-FP32"]
    row = {
        "params": n_params, "d_ff": d_ff, "sec": round(el, 1), "peak_vram_gb": peak_gb,
        "fb_gains": model.feedback_gains(), "picard_eval_sweep": p_sweep, **metrics,
    }
    print(
        f"  Picard-8.2M | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | 1x={metrics['bpb_1x_256']:.4f} | "
        f"4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | Q4={metrics['q4_4x']:.4f} | "
        f"Q2={metrics['q2_4x']:.4f} | P_sweep={p_sweep} | fb={row['fb_gains']} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return {"Picard-8.2M(P=2)": row, "TD384-FP32(Phase6_ref)": {"sec": td384["sec"], "peak_vram_gb": td384["peak_vram_gb"], **td384["master"]}}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    vm = run_part7a1_register_vm()
    mqar = run_part7a2_mqar()
    lm = run_part7a3_8m_lm()

    td_vm = vm["TrueDense-k1(2L)"]
    pc_vm = vm["Picard-DeltaNet(P=2)"]
    pc_m = mqar["Picard-DeltaNet(P=2)"]
    td_m = mqar["TrueDense-k1(Phase6_ref)"]
    pc_lm = lm["Picard-8.2M(P=2)"]

    gates = {
        "reg_2x_gain_pp": round(pc_vm["acc_2x"] - td_vm["acc_2x"], 2),
        "reg_4x_gain_pp": round(pc_vm["acc_4x"] - td_vm["acc_4x"], 2),
        "reg_ge_30pp": (pc_vm["acc_2x"] - td_vm["acc_2x"] >= 30.0) and (pc_vm["acc_4x"] - td_vm["acc_4x"] >= 30.0),
        "mqar_4x_gain_pp": round(pc_m["acc_4x"] - td_m["acc_4x"], 2),
        "mqar_ge_15pp": (pc_m["acc_4x"] - td_m["acc_4x"]) >= 15.0,
        "lm_4x_le_1.020": pc_lm["bpb_4x_1024"] <= 1.020,
    }
    out = {"part7a1_register_vm": vm, "part7a2_mqar": mqar, "part7a3_8m_lm": lm, "kill_gates": gates}
    Path("results/results_v13_pillar7a_picard.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v13_pillar7a_picard.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
