"""Benchmark V3 Part 2: Four Zero-Shortcut Algorithmic Length-Extrapolation Benchmarks (~85K Matched Params).

  1. Running Parity (Z_2, Canonical Negative-Eigenvalue Test):
     Train L=16 -> OOD tail 2x (32), 4x (64), 8x (128) + K=64 + Q4_0-LS 4-bit.
     Directly proves Householder eta in (0, 2) breaks the positive-eigenvalue linear-RNN ceiling!
  2. Non-Abelian Dihedral Group D_4 State Tracking (8 States, 3 Generators: e, r90, flip; s*r != r*s):
     Train L=16 -> OOD tail 2x (32), 4x (64), 8x (128) + K=64 + Q4_0-LS 4-bit.
  3. Dynamic Overwrite MQAR (Memory Erasure Stress Test, strictly without-replacement queries):
     Keys written then overwritten with strictly different values; tests 1x (18w) -> 4x (72w) + Overwrite-Only acc.
  4. 2-Hop Chained Associative Recall (A->B, B->C, ? A -> C in 1 forward pass, random pair order):
     Tests multi-hop latent composition at 1x (8 chains) -> 2x (16 chains) -> 3x (24 chains) + K=64 + Q4_0-LS.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bloch_llb import BlochLLBDelta
from models import GRUControl, LoopedGPT, count_params
from so3_v2 import eval_q4_0_ls
from so3_v3 import EuclideanDeltaNetV2, KroneckerEuclideanDeltaNet


# --- Task 1A: Exact Running Parity (Z_2) ---

def sample_parity_batch(batch_size: int, seq_len: int, rng: torch.Generator):
    xs = torch.randint(0, 2, (batch_size, seq_len), generator=rng)
    ys = torch.cumsum(xs, dim=1) % 2
    return xs, ys


# --- Task 1B: Non-Abelian Dihedral Group D_4 (8 Elements: r^k * s^f, k in 0..3, f in 0..1) ---
# Element id = 4*f + k. Multiplication: (r^k1 s^f1)(r^k2 s^f2) = r^{(k1 + (-1)^f1 * k2) mod 4} s^{(f1 ^ f2)}
def build_d4_table() -> torch.Tensor:
    table = torch.zeros(8, 8, dtype=torch.long)
    for a in range(8):
        f1, k1 = a // 4, a % 4
        for b in range(8):
            f2, k2 = b // 4, b % 4
            k = (k1 + (k2 if f1 == 0 else -k2)) % 4
            f = f1 ^ f2
            table[a, b] = 4 * f + k
    assert not (table == table.T).all(), "D_4 must be non-abelian"
    return table


D4_TABLE = build_d4_table()
# 3 generators generating full D_4: 0=e (id=0), 1=r (id=1, 90deg rot), 2=s (id=4, reflection)
D4_GENS = torch.tensor([0, 1, 4], dtype=torch.long)


def sample_d4_batch(batch_size: int, seq_len: int, rng: torch.Generator):
    g_idx = torch.randint(0, 3, (batch_size, seq_len), generator=rng)
    elems = D4_GENS[g_idx]
    ys = torch.empty_like(g_idx)
    cur = elems[:, 0]
    ys[:, 0] = cur
    for t in range(1, seq_len):
        cur = D4_TABLE[cur, elems[:, t]]
        ys[:, t] = cur
    return g_idx, ys


# --- Task 2: Dynamic Overwrite MQAR (Strict Without-Replacement Queries) ---

def sample_overwrite_mqar_batch(
    batch_size: int,
    n_unique: int,
    n_overwrites: int,
    n_queries: int,
    n_keys: int = 64,
    n_vals: int = 32,
    rng: torch.Generator | None = None,
):
    assert n_unique <= n_keys and n_overwrites <= n_unique and n_queries <= n_unique
    Q_TOK = n_keys + n_vals
    val_off = n_keys
    n_writes = n_unique + n_overwrites
    T = 2 * n_writes + 2 * n_queries
    xs = torch.zeros(batch_size, T, dtype=torch.long)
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
            xs[b, 2 * p] = kk
            xs[b, 2 * p + 1] = vv

        n_q_ow = min(n_overwrites, n_queries // 2)
        n_q_single = n_queries - n_q_ow
        single_idx = [i for i in range(n_unique) if i not in ow_set]
        q_ow = ow_idx[torch.randperm(n_overwrites, generator=rng)[:n_q_ow]].tolist()
        q_sg = [single_idx[i] for i in torch.randperm(len(single_idx), generator=rng)[:n_q_single].tolist()]
        q_chosen = q_ow + q_sg
        perm_q = torch.randperm(n_queries, generator=rng).tolist()
        base = 2 * n_writes
        for qi, pi in enumerate(perm_q):
            idx_i = q_chosen[pi]
            k_i = int(keys[idx_i])
            xs[b, base + 2 * qi] = Q_TOK
            xs[b, base + 2 * qi + 1] = k_i
            q_pos[b, qi] = base + 2 * qi + 1
            targets[b, qi] = latest[k_i]
            is_ow[b, qi] = idx_i in ow_set
    return xs, q_pos, targets, is_ow


# --- Task 3: 2-Hop Chained Associative Recall (A->B, B->C, ? A -> C) ---

def sample_2hop_chain_batch(
    batch_size: int,
    n_chains: int,
    n_queries: int,
    n_entities: int = 32,
    rng: torch.Generator | None = None,
):
    assert n_chains <= n_entities and n_queries <= n_chains
    Q_TOK = 3 * n_entities
    n_pairs = 2 * n_chains
    T = 2 * n_pairs + 2 * n_queries
    xs = torch.zeros(batch_size, T, dtype=torch.long)
    q_pos = torch.zeros(batch_size, n_queries, dtype=torch.long)
    targets = torch.zeros(batch_size, n_queries, dtype=torch.long)

    for b in range(batch_size):
        a_keys = torch.randperm(n_entities, generator=rng)[:n_chains]
        b_keys = torch.randperm(n_entities, generator=rng)[:n_chains] + n_entities
        c_vals = torch.randint(0, n_entities, (n_chains,), generator=rng) + 2 * n_entities

        pairs = []
        for i in range(n_chains):
            pairs.append((int(a_keys[i]), int(b_keys[i])))
            pairs.append((int(b_keys[i]), int(c_vals[i])))
        order = torch.randperm(n_pairs, generator=rng).tolist()
        for p, oi in enumerate(order):
            xs[b, 2 * p] = pairs[oi][0]
            xs[b, 2 * p + 1] = pairs[oi][1]

        q_sel = torch.randperm(n_chains, generator=rng)[:n_queries]
        base = 2 * n_pairs
        for qi, ci in enumerate(q_sel.tolist()):
            xs[b, base + 2 * qi] = Q_TOK
            xs[b, base + 2 * qi + 1] = int(a_keys[ci])
            q_pos[b, qi] = base + 2 * qi + 1
            targets[b, qi] = int(c_vals[ci])
    return xs, q_pos, targets


def self_check_tasks():
    g = torch.Generator().manual_seed(0)
    px, py = sample_parity_batch(4, 16, g)
    assert (py[:, -1] == (px.sum(dim=1) % 2)).all()
    dx, dy = sample_d4_batch(4, 16, g)
    for b in range(4):
        acc = int(D4_GENS[int(dx[b, 0])])
        for t in range(1, 16):
            acc = int(D4_TABLE[acc, int(D4_GENS[int(dx[b, t])])])
            assert acc == int(dy[b, t])
    ox, oqp, otgt, oow = sample_overwrite_mqar_batch(8, 12, 6, 8, rng=g)
    for b in range(8):
        assert len({int(ox[b, int(p)]) for p in oqp[b]}) == 8
    cx, cqp, ctgt = sample_2hop_chain_batch(8, 8, 6, rng=g)
    for b in range(8):
        ab, bc = {}, {}
        for p in range(16):
            k, v = int(cx[b, 2 * p]), int(cx[b, 2 * p + 1])
            (ab if k < 32 else bc)[k] = v
        for qi in range(6):
            assert bc[ab[int(cx[b, int(cqp[b, qi])])]] == int(ctgt[b, qi])
    print("bench_v3_algo.self_check_tasks PASSED (Parity Z_2, Non-Abelian D_4, Overwrite MQAR, 2-Hop Chain)")


# --- Generic State-Tracking Runner (Parity & D_4) ---

def run_state_tracking(title: str, sampler, vocab_size: int, n_classes: int, steps: int = 1000, seed: int = 42):
    print(f"\n=== {title} (Train L=16 -> OOD Tail 2x=32, 4x=64, 8x=128) ===")
    V = max(vocab_size, n_classes)
    specs = [
        ("LoopedGPT(K=4)", lambda: LoopedGPT(V, d_model=80, n_heads=4, n_loops=4, ff_mult=2.0), 0.0),
        ("GRUControl(1L)", lambda: GRUControl(V, d_model=128, n_layers=1), 0.0),
        ("EuclidDelta(posEta)", lambda: EuclideanDeltaNetV2(V, d_model=66, n_heads=6, n_layers=2, ff_mult=1.5, householder=False), 0.0),
        ("EuclidDelta(HH)", lambda: EuclideanDeltaNetV2(V, d_model=66, n_heads=6, n_layers=2, ff_mult=1.5, householder=True), 0.0),
        ("KroneckerEuclid(HH)", lambda: KroneckerEuclideanDeltaNet(V, n_groups=40, n_heads=8, n_layers=2, ff_expand=3.0, householder=True), 0.0),
        ("BlochLLB(posEta)", lambda: BlochLLBDelta(V, n_spins=40, n_heads=8, n_layers=2, n_loops=4, ff_expand=2.6, householder=False, so3_equivariant=False), 0.03),
        ("BlochLLB-Free(HH)", lambda: BlochLLBDelta(V, n_spins=40, n_heads=8, n_layers=2, n_loops=4, ff_expand=2.6, householder=True, so3_equivariant=False), 0.03),
    ]

    results = {}
    for name, ctor, eq_w in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
        for step in range(steps):
            xs, ys = sampler(64, 16, g)
            xs, ys = xs.to(DEVICE), ys.to(DEVICE)
            logits, eq_loss = model(xs)
            loss = F.cross_entropy(logits[..., :n_classes].reshape(-1, n_classes), ys.reshape(-1)) + eq_w * eq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        elapsed = time.time() - t0

        def ev_tail(L, start_t, nl=None):
            model.eval()
            gg = torch.Generator().manual_seed(1000 + L)
            corr, tot = 0, 0
            with torch.no_grad():
                for _ in range(12):
                    xs, ys = sampler(64, L, gg)
                    xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                    lg, _ = model(xs, n_loops=nl)
                    pred = lg[:, start_t:, :n_classes].argmax(-1)
                    corr += (pred == ys[:, start_t:]).sum().item()
                    tot += ys[:, start_t:].numel()
            return 100.0 * corr / tot

        a1 = ev_tail(16, 0)
        a2 = ev_tail(32, 16)
        a4 = ev_tail(64, 32)
        a8 = ev_tail(128, 64)
        ak64 = ev_tail(64, 32, nl=64) if isinstance(model, BlochLLBDelta) else None
        aq4 = eval_q4_0_ls(model, lambda m: ev_tail(64, 32), block_size=32)

        row = {
            "params": n_params,
            "sec": round(elapsed, 1),
            "acc_1x_16": round(a1, 2),
            "ood_2x_tail": round(a2, 2),
            "ood_4x_tail": round(a4, 2),
            "ood_8x_tail": round(a8, 2),
            "ood_4x_k64": round(ak64, 2) if ak64 is not None else None,
            "q4ls_4x_tail": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:20s} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | 4x={a4:5.1f}% | "
            f"8x={a8:5.1f}% | K64@4x={str(row['ood_4x_k64']):>5s} | Q4LS@4x={aq4:5.1f}% ({elapsed:.1f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()
    return results


def run_overwrite_mqar(steps: int = 1600, batch_size: int = 64, seed: int = 42):
    print("\n=== ALGO 3: Dynamic Overwrite MQAR (Memory Erasure Stress Test, 1x=18w -> 4x=72w) ===")
    V = 64 + 32 + 1  # 97
    specs = [
        ("LoopedGPT(K=4)", lambda: LoopedGPT(V, d_model=80, n_heads=4, n_loops=4, ff_mult=2.0), 0.0),
        ("EuclidDelta(posEta)", lambda: EuclideanDeltaNetV2(V, d_model=66, n_heads=6, n_layers=2, ff_mult=1.5, householder=False), 0.0),
        ("EuclidDelta(HH)", lambda: EuclideanDeltaNetV2(V, d_model=66, n_heads=6, n_layers=2, ff_mult=1.5, householder=True), 0.0),
        ("KroneckerEuclid(HH)", lambda: KroneckerEuclideanDeltaNet(V, n_groups=40, n_heads=8, n_layers=2, ff_expand=3.0, householder=True), 0.0),
        ("BlochLLB-Free(HH)", lambda: BlochLLBDelta(V, n_spins=40, n_heads=8, n_layers=2, n_loops=4, ff_expand=2.6, householder=True, so3_equivariant=False), 0.03),
    ]

    results = {}
    for name, ctor, eq_w in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
        for step in range(steps):
            xs, qp, tgt, _ = sample_overwrite_mqar_batch(batch_size, 12, 6, 8, rng=g)
            xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
            logits, eq_loss = model(xs)
            bi = torch.arange(batch_size, device=DEVICE).unsqueeze(1).expand_as(qp)
            loss = F.cross_entropy(logits[bi, qp].reshape(-1, V), tgt.reshape(-1)) + eq_w * eq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 800 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        elapsed = time.time() - t0

        def ev(nu, now, nq, nl=None):
            model.eval()
            gg = torch.Generator().manual_seed(2000 + nu)
            corr, tot, ow_c, ow_t = 0, 0, 0, 0
            with torch.no_grad():
                for _ in range(14):
                    xs, qp, tgt, is_ow = sample_overwrite_mqar_batch(64, nu, now, nq, rng=gg)
                    xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                    lg, _ = model(xs, n_loops=nl)
                    bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
                    hit = lg[bi, qp].argmax(-1) == tgt
                    corr += hit.sum().item()
                    tot += tgt.numel()
                    ow_c += hit[is_ow].sum().item()
                    ow_t += is_ow.sum().item()
            return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

        a1, ow1 = ev(12, 6, 8)
        a2, ow2 = ev(24, 12, 16)
        a3, ow3 = ev(36, 18, 24)
        a4, ow4 = ev(48, 24, 32)
        ak64 = ev(24, 12, 16, nl=64)[0] if isinstance(model, BlochLLBDelta) else None
        aq4 = eval_q4_0_ls(model, lambda m: ev(24, 12, 16)[0], block_size=32)

        row = {
            "params": n_params,
            "sec": round(elapsed, 1),
            "acc_1x": round(a1, 2),
            "ow_1x": round(ow1, 2),
            "acc_2x": round(a2, 2),
            "ow_2x": round(ow2, 2),
            "acc_3x": round(a3, 2),
            "ow_3x": round(ow3, 2),
            "acc_4x": round(a4, 2),
            "ow_4x": round(ow4, 2),
            "acc_2x_k64": round(ak64, 2) if ak64 is not None else None,
            "q4ls_2x": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:20s} | {n_params:6d}p | 1x={a1:5.1f}%(ow={ow1:4.1f}%) | 2x={a2:5.1f}%(ow={ow2:4.1f}%) | "
            f"3x={a3:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%) | K64={str(row['acc_2x_k64']):>5s} | Q4LS={aq4:5.1f}% ({elapsed:.1f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()
    return results


def run_2hop_chain(steps: int = 1800, batch_size: int = 64, seed: int = 42):
    print("\n=== ALGO 4: 2-Hop Chained Associative Recall (A->B, B->C, ? A -> C, 1x=8ch -> 3x=24ch) ===")
    V = 3 * 32 + 1  # 97
    specs = [
        ("LoopedGPT(K=4)", lambda: LoopedGPT(V, d_model=80, n_heads=4, n_loops=4, ff_mult=2.0), 0.0),
        ("EuclidDelta(HH,3L)", lambda: EuclideanDeltaNetV2(V, d_model=60, n_heads=6, n_layers=3, ff_mult=1.5, householder=True), 0.0),
        ("KroneckerEuclid(3L)", lambda: KroneckerEuclideanDeltaNet(V, n_groups=32, n_heads=8, n_layers=3, ff_expand=3.0, householder=True), 0.0),
        ("BlochLLB-Free(3L)", lambda: BlochLLBDelta(V, n_spins=32, n_heads=8, n_layers=3, n_loops=4, ff_expand=2.6, householder=True, so3_equivariant=False), 0.03),
    ]

    results = {}
    for name, ctor, eq_w in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)

        t0 = time.time()
        model.train()
        for step in range(steps):
            xs, qp, tgt = sample_2hop_chain_batch(batch_size, n_chains=8, n_queries=6, rng=g)
            xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
            logits, eq_loss = model(xs)
            bi = torch.arange(batch_size, device=DEVICE).unsqueeze(1).expand_as(qp)
            loss = F.cross_entropy(logits[bi, qp].reshape(-1, V), tgt.reshape(-1)) + eq_w * eq_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 900 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        elapsed = time.time() - t0

        def ev(nch, nq, nl=None):
            model.eval()
            gg = torch.Generator().manual_seed(3000 + nch)
            corr, tot = 0, 0
            with torch.no_grad():
                for _ in range(14):
                    xs, qp, tgt = sample_2hop_chain_batch(64, nch, nq, rng=gg)
                    xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
                    lg, _ = model(xs, n_loops=nl)
                    bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
                    corr += (lg[bi, qp].argmax(-1) == tgt).sum().item()
                    tot += tgt.numel()
            return 100.0 * corr / tot

        a1 = ev(8, 6)
        a2 = ev(16, 12)
        a3 = ev(24, 16)
        ak64 = ev(16, 12, nl=64) if isinstance(model, BlochLLBDelta) else None
        aq4 = eval_q4_0_ls(model, lambda m: ev(16, 12), block_size=32)

        row = {
            "params": n_params,
            "sec": round(elapsed, 1),
            "acc_1x_8ch": round(a1, 2),
            "acc_2x_16ch": round(a2, 2),
            "acc_3x_24ch": round(a3, 2),
            "acc_2x_k64": round(ak64, 2) if ak64 is not None else None,
            "q4ls_2x": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:20s} | {n_params:6d}p | 1x(8ch)={a1:5.1f}% | 2x(16ch)={a2:5.1f}% | "
            f"3x(24ch)={a3:5.1f}% | K64@2x={str(row['acc_2x_k64']):>5s} | Q4LS@2x={aq4:5.1f}% ({elapsed:.1f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()
    return results


def main():
    self_check_tasks()
    if "--check" in sys.argv:
        return
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    out = {
        "algo1_parity_z2": run_state_tracking("ALGO 1: Running Parity (Z_2)", sample_parity_batch, 2, 2, steps=800),
        "algo2_dihedral_d4": run_state_tracking("ALGO 2: Non-Abelian Dihedral Group D_4 (8 States)", sample_d4_batch, 3, 8, steps=1200),
        "algo3_overwrite_mqar": run_overwrite_mqar(),
        "algo4_2hop_chain": run_2hop_chain(),
    }
    Path("results_v3_algo.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v3_algo.json")


if __name__ == "__main__":
    main()
