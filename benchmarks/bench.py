"""Falsifiable benchmark suite for @cirnosad's SU(2)+LLG+Glial ("spinformer") claims.

Three controlled experiments with strict parameter parity:
  1. Hierarchical EVAL mod 5 (ID 2-5 ops -> OOD 7-10 ops + Depth-10 + K=6->8 + pruning + W8A8)
  2. Byte-level Language Modeling (1x=128 -> 4x=512 length drift + Lyapunov + outliers + W8A8)
  3. Symmetry vs. Random-Fact SVD Compression Control (testing @WissBuilds's entropy boundary)
"""

import glob
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import GRUControl, LoopedGPT, StandardGPT, SU2Spinformer, count_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- Diagnostics: Lyapunov, Outliers, W8A8, Channel/Rotor Pruning ---

@torch.no_grad()
def measure_lyapunov_and_outliers(model: nn.Module, x: torch.Tensor, eps: float = 1e-3) -> tuple[float, float]:
    """Empirical Lyapunov exponent lambda_L over K steps and activation outlier ratio max|x|/rms(x)."""
    model.eval()
    _, _, flat0, state0 = model(x, return_extras=True)
    # Outlier ratio on final pre-head representation
    rms = flat0.pow(2).mean().sqrt().clamp_min(1e-8)
    s_act = (flat0.abs().max() / rms).item()

    # Initial perturbation
    K = getattr(model, "n_loops", None) or getattr(model, "blocks", None)
    n_steps = K if isinstance(K, int) else (len(K) if K is not None else 1)

    if hasattr(model, "init_state"):
        m0, _ = model.init_state(x)
        noise = torch.randn_like(m0)
        # Project noise tangent to S^2 so ||delta_0|| is exact on the sphere
        noise = noise - (noise * m0).sum(dim=-1, keepdim=True) * m0
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8) * eps
        _, _, _, state1 = model(x, return_extras=True, init_perturb=noise)
        d0 = noise.norm(dim=-1).mean().item()
        dK = (state1 - state0).norm(dim=-1).mean().item()
    else:
        emb = model.tok_emb(x)
        noise = torch.randn_like(emb)
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8) * eps
        _, _, _, state1 = model(x, return_extras=True, init_perturb=noise)
        d0 = noise.norm(dim=-1).mean().item()
        dK = (state1 - state0).norm(dim=-1).mean().item()

    lyap = math.log(max(dK, 1e-12) / max(d0, 1e-12)) / max(n_steps, 1)
    return lyap, s_act


def quantize_sym_int8(t: torch.Tensor) -> torch.Tensor:
    scale = t.abs().max().clamp_min(1e-8) / 127.0
    return (t / scale).round().clamp(-127, 127) * scale


@torch.no_grad()
def eval_w8a8(model: nn.Module, eval_fn):
    """Per-tensor symmetric W8A8 weight + pre-head activation quantization."""
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        for name, p in model.named_parameters():
            p.data.copy_(quantize_sym_int8(p.data))
        # Wrap head to quantize incoming activations
        orig_forward = model.head.forward

        def q_head(inp):
            return orig_forward(quantize_sym_int8(inp))

        model.head.forward = q_head
        try:
            res = eval_fn(model)
        finally:
            model.head.forward = orig_forward
    finally:
        model.load_state_dict(saved)
    return res


def channel_importance(model: nn.Module) -> torch.Tensor:
    """Rank spin rotors (3D groups) or hidden channels by readout head L2 weight norm."""
    w = model.head.weight.detach()  # (V, D)
    if isinstance(model, SU2Spinformer):
        w = w.view(w.shape[0], model.n_spins, 3)
        return w.pow(2).sum(dim=(0, 2)).sqrt()  # (n_spins,)
    return w.pow(2).sum(dim=0).sqrt()  # (D,)


def make_keep_mask(imp: torch.Tensor, keep_frac: float) -> torch.Tensor:
    n = imp.numel()
    k = max(1, int(round(n * keep_frac)))
    idx = torch.topk(imp, k).indices
    mask = torch.zeros(n, device=imp.device)
    mask[idx] = 1.0
    return mask


# --- Experiment 1: Hierarchical EVAL mod 5 ---

EVAL_VOCAB = ["<pad>", "0", "1", "2", "3", "4", "+", "-", "*", "(", ")", "="]
EVAL_STOI = {c: i for i, c in enumerate(EVAL_VOCAB)}
OPS = ["+", "-", "*"]


def gen_expr(n_ops: int, rng: random.Random) -> tuple[str, int]:
    """Generate a random binary expression tree with exact n_ops operators, evaluated mod 5."""
    if n_ops == 0:
        v = rng.randint(0, 4)
        return str(v), v
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = n_ops - 1 - left_ops
    ls, lv = gen_expr(left_ops, rng)
    rs, rv = gen_expr(right_ops, rng)
    op = rng.choice(OPS)
    if op == "+":
        val = (lv + rv) % 5
    elif op == "-":
        val = (lv - rv) % 5
    else:
        val = (lv * rv) % 5
    return f"({ls}{op}{rs})", val


def build_eval_dataset(n_samples: int, min_ops: int, max_ops: int, seed: int, max_len: int):
    rng = random.Random(seed)
    xs = torch.zeros((n_samples, max_len), dtype=torch.long)
    ys = torch.zeros(n_samples, dtype=torch.long)
    pos = torch.zeros(n_samples, dtype=torch.long)
    for i in range(n_samples):
        n_ops = rng.randint(min_ops, max_ops)
        s, val = gen_expr(n_ops, rng)
        toks = [EVAL_STOI[c] for c in (s + "=")]
        L = len(toks)
        assert L <= max_len, f"expr len {L} > {max_len}"
        xs[i, :L] = torch.tensor(toks, dtype=torch.long)
        ys[i] = val + 1  # token id for "0".."4" is 1..5
        pos[i] = L - 1
    return xs, ys, pos


@torch.no_grad()
def eval_mod5_acc(model, xs, ys, pos, n_loops=None, channel_mask=None, batch_size=256) -> float:
    model.eval()
    correct = 0
    total = xs.shape[0]
    for i in range(0, total, batch_size):
        xb = xs[i : i + batch_size].to(DEVICE)
        yb = ys[i : i + batch_size].to(DEVICE)
        pb = pos[i : i + batch_size].to(DEVICE)
        logits, _ = model(xb, n_loops=n_loops, channel_mask=channel_mask)
        pred = logits[torch.arange(xb.shape[0], device=DEVICE), pb].argmax(dim=-1)
        correct += (pred == yb).sum().item()
    return 100.0 * correct / total


def run_exp1_eval_mod5(steps: int = 1000, batch_size: int = 128, seed: int = 42):
    print("\n=== EXP 1: Hierarchical EVAL mod 5 (ID 2-5 ops -> OOD 7-10 ops + Pruning) ===")
    max_len = 48  # 10 ops -> max 4*10 + 2 = 42 chars
    tr_x, tr_y, tr_p = build_eval_dataset(24000, 2, 5, seed=100, max_len=max_len)
    va_x, va_y, va_p = build_eval_dataset(2000, 2, 5, seed=200, max_len=max_len)
    ood_x, ood_y, ood_p = build_eval_dataset(2000, 7, 10, seed=300, max_len=max_len)
    d10_x, d10_y, d10_p = build_eval_dataset(1000, 10, 10, seed=400, max_len=max_len)

    V = len(EVAL_VOCAB)
    # Parameter-matched ~37K params each
    configs = [
        ("LoopedGPT(K=6)", lambda: LoopedGPT(V, d_model=64, n_heads=4, n_loops=6, ff_mult=2.25), 0.0),
        ("GRUControl", lambda: GRUControl(V, d_model=76, n_layers=1), 0.0),
        ("SU2-Overdamped", lambda: SU2Spinformer(V, n_spins=96, n_scales=4, n_loops=6, use_llg=False), 0.05),
        ("SU2-LLG+Glial", lambda: SU2Spinformer(V, n_spins=96, n_scales=4, n_loops=6, use_llg=True), 0.05),
    ]

    results = {}
    for name, ctor, fp_w in configs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.time()
        model.train()
        N = tr_x.shape[0]
        for step in range(steps):
            idx = torch.randint(0, N, (batch_size,))
            xb, yb, pb = tr_x[idx].to(DEVICE), tr_y[idx].to(DEVICE), tr_p[idx].to(DEVICE)
            logits, fp_loss = model(xb)
            pred_logits = logits[torch.arange(batch_size, device=DEVICE), pb]
            loss = F.cross_entropy(pred_logits, yb) + fp_w * fp_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 500 == 0:
                print(f"  [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        elapsed = time.time() - t0

        id_acc = eval_mod5_acc(model, va_x, va_y, va_p)
        ood_acc = eval_mod5_acc(model, ood_x, ood_y, ood_p)
        d10_acc = eval_mod5_acc(model, d10_x, d10_y, d10_p)
        k8_ood = eval_mod5_acc(model, ood_x, ood_y, ood_p, n_loops=8) if hasattr(model, "n_loops") else None
        lyap, s_act = measure_lyapunov_and_outliers(model, ood_x[:128].to(DEVICE))
        w8_ood = eval_w8a8(model, lambda m: eval_mod5_acc(m, ood_x, ood_y, ood_p))

        imp = channel_importance(model)
        prune = {}
        for frac in [1.0, 0.5, 0.25, 0.125]:
            mask = make_keep_mask(imp, frac)
            prune[f"{int(frac*100)}%"] = round(eval_mod5_acc(model, ood_x, ood_y, ood_p, channel_mask=mask), 2)

        row = {
            "params": n_params,
            "kb_q15": round(n_params * 2 / 1024, 1),
            "sec": round(elapsed, 1),
            "id_acc": round(id_acc, 2),
            "ood_acc": round(ood_acc, 2),
            "depth10_acc": round(d10_acc, 2),
            "k8_ood": round(k8_ood, 2) if k8_ood is not None else None,
            "w8a8_ood": round(w8_ood, 2),
            "lyap": round(lyap, 3),
            "s_act": round(s_act, 2),
            "prune_ood": prune,
        }
        results[name] = row
        print(
            f"{name:15s} | {n_params:6d}p | ID={id_acc:5.1f}% | OOD={ood_acc:5.1f}% | "
            f"D10={d10_acc:5.1f}% | K8={str(row['k8_ood']):>5s} | W8={w8_ood:5.1f}% | "
            f"lyap={lyap:+.3f} | S_act={s_act:5.2f} | prune={prune} ({elapsed:.1f}s)"
        )
    return results


# --- Experiment 2: Byte-Level LM (1x=128 -> 4x=512 Context Drift) ---

def load_offline_byte_corpus(max_bytes: int = 900_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic offline UTF-8 byte corpus from local Python stdlib source + docstrings."""
    py_dir = os.path.dirname(os.__file__)
    files = sorted(glob.glob(os.path.join(py_dir, "*.py")))
    chunks = []
    total = 0
    for fp in files:
        try:
            b = Path(fp).read_bytes()
        except OSError:
            continue
        chunks.append(b)
        total += len(b)
        if total >= max_bytes:
            break
    raw = b"".join(chunks)[:max_bytes]
    data = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.9 * len(data))
    return data[:split], data[split:]


@torch.no_grad()
def eval_bpb(model, data: torch.Tensor, seq_len: int, n_batches: int = 24, batch_size: int = 16, n_loops=None) -> float:
    model.eval()
    total_loss = 0.0
    stride = max(1, (len(data) - seq_len - 1) // (n_batches * batch_size))
    count = 0
    for b in range(n_batches):
        starts = [((b * batch_size + j) * stride) % (len(data) - seq_len - 1) for j in range(batch_size)]
        xb = torch.stack([data[s : s + seq_len] for s in starts]).to(DEVICE)
        yb = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts]).to(DEVICE)
        logits, _ = model(xb, n_loops=n_loops)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        total_loss += loss.item()
        count += 1
    return (total_loss / count) / math.log(2.0)


def run_exp2_byte_lm(steps: int = 700, batch_size: int = 24, seed: int = 42):
    print("\n=== EXP 2: Byte-Level LM (V=256, 1x=128 -> 4x=512 Length Extrapolation) ===")
    tr_data, va_data = load_offline_byte_corpus(900_000)
    T1, T4 = 128, 512
    V = 256

    # Parameter-matched ~175K params each
    configs = [
        ("StandardGPT(4L)", lambda: StandardGPT(V, d_model=64, n_heads=4, n_layers=4, ff_mult=2.25), 0.0),
        ("LoopedGPT(K=6)", lambda: LoopedGPT(V, d_model=120, n_heads=4, n_loops=6, ff_mult=2), 0.0),
        ("SU2-Overdamped", lambda: SU2Spinformer(V, n_spins=96, n_scales=4, n_loops=6, use_llg=False), 0.05),
        ("SU2-LLG+Glial", lambda: SU2Spinformer(V, n_spins=96, n_scales=4, n_loops=6, use_llg=True), 0.05),
    ]

    results = {}
    for name, ctor, fp_w in configs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        t0 = time.time()
        model.train()
        max_start = len(tr_data) - T1 - 1
        for step in range(steps):
            starts = torch.randint(0, max_start, (batch_size,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            logits, fp_loss = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1)) + fp_w * fp_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 350 == 0:
                print(f"  [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        elapsed = time.time() - t0

        bpb_1x = eval_bpb(model, va_data, T1)
        bpb_4x = eval_bpb(model, va_data, T4)
        drift = bpb_4x - bpb_1x
        k8_4x = eval_bpb(model, va_data, T4, n_loops=8) if hasattr(model, "n_loops") else None
        probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(16)]).to(DEVICE)
        lyap, s_act = measure_lyapunov_and_outliers(model, probe_x)
        w8_4x = eval_w8a8(model, lambda m: eval_bpb(m, va_data, T4))
        w8_delta = w8_4x - bpb_4x

        row = {
            "params": n_params,
            "sec": round(elapsed, 1),
            "bpb_1x": round(bpb_1x, 4),
            "bpb_4x": round(bpb_4x, 4),
            "drift_1x_4x": round(drift, 4),
            "k8_4x_bpb": round(k8_4x, 4) if k8_4x is not None else None,
            "w8a8_delta_4x": round(w8_delta, 4),
            "lyap": round(lyap, 3),
            "s_act": round(s_act, 2),
        }
        results[name] = row
        print(
            f"{name:15s} | {n_params:6d}p | 1x={bpb_1x:.3f} | 4x={bpb_4x:.3f} | "
            f"drift={drift:+.4f} | K8@4x={str(row['k8_4x_bpb']):>6s} | "
            f"W8Δ={w8_delta:+.4f} | lyap={lyap:+.3f} | S_act={s_act:5.2f} ({elapsed:.1f}s)"
        )
    return results


# --- Experiment 3: Symmetry vs. Random-Fact SVD Compression Control ---

def svd_truncate_linear(layer: nn.Linear, keep_rank: int):
    with torch.no_grad():
        U, S, Vh = torch.linalg.svd(layer.weight.data, full_matrices=False)
        r = max(1, min(keep_rank, S.numel()))
        layer.weight.data.copy_((U[:, :r] * S[:r]) @ Vh[:r, :])


def run_exp3_entropy_control(seed: int = 42):
    print("\n=== EXP 3: Symmetry vs. Random-Fact SVD Compression Control ===")
    set_seed(seed)

    # Task A: 128 random key -> value associations (high entropy, 0 symmetry)
    keys = F.normalize(torch.randn(128, 32, device=DEVICE), dim=-1)
    vals = torch.randint(0, 16, (128,), device=DEVICE)

    # Task B: D4-symmetric 4x4 board score sign (corner + edge - center symmetry, 2000 boards)
    boards = torch.randint(-1, 2, (2000, 4, 4), device=DEVICE, dtype=torch.float32)
    sym_w = torch.tensor(
        [[3.0, -1.0, -1.0, 3.0],
         [-1.0, 1.0, 1.0, -1.0],
         [-1.0, 1.0, 1.0, -1.0],
         [3.0, -1.0, -1.0, 3.0]],
        device=DEVICE,
    )
    # Nonlinear symmetric rule (depends only on D4-invariant weighted sum + squared norm)
    scores = (boards * sym_w).sum(dim=(1, 2)) + 0.25 * (boards.sum(dim=(1, 2))).pow(2) - 2.0
    sym_y = (scores > 0).long()
    sym_x = boards.view(2000, 16)

    def train_and_svd(x_tr, y_tr, x_te, y_te, in_d, out_d, hidden=64, epochs=1200):
        net = nn.Sequential(nn.Linear(in_d, hidden), nn.Tanh(), nn.Linear(hidden, out_d)).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
        for _ in range(epochs):
            loss = F.cross_entropy(net(x_tr), y_tr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        saved = {k: v.detach().clone() for k, v in net.state_dict().items()}
        curve = {}
        max_r = min(in_d, hidden)
        for frac in [1.0, 0.75, 0.5, 0.25, 0.125]:
            net.load_state_dict(saved)
            r = max(1, int(round(max_r * frac)))
            if frac < 1.0:
                svd_truncate_linear(net[0], r)
            with torch.no_grad():
                acc = 100.0 * (net(x_te).argmax(-1) == y_te).float().mean().item()
            curve[f"r={r}({int(frac*100)}%)"] = round(acc, 1)
        return curve

    rand_curve = train_and_svd(keys, vals, keys, vals, in_d=32, out_d=16, hidden=64, epochs=1500)
    sym_curve = train_and_svd(sym_x[:1500], sym_y[:1500], sym_x[1500:], sym_y[1500:], in_d=16, out_d=2, hidden=64, epochs=800)
    print(f"Random 128 K-V Facts (no symmetry): {rand_curve}")
    print(f"D4-Symmetric 4x4 Board Rule:        {sym_curve}")
    return {"random_128_kv": rand_curve, "d4_symmetric_board": sym_curve}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "exp1_eval_mod5": run_exp1_eval_mod5(),
        "exp2_byte_lm": run_exp2_byte_lm(),
        "exp3_entropy_control": run_exp3_entropy_control(),
    }
    Path("results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results.json")


if __name__ == "__main__":
    main()
