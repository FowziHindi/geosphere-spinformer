"""Phase 8 Pillar 8A Benchmark: Hindsight-Distilled Episodic Utility.

  - Part 8A.1: Sparse-Needle Overwrite MQAR (12.5% density, ep_chunk=8, k=1, 2L ~128K, 1,600 steps)
               confirming Hindsight-Episodic keeps >= 90% on 4x and 8x.
  - Part 8A.2: Matched 8.2M Byte LM (d=384, H=8, 6L, d_ff=416, ep=(2,5), Muon 0.003, 1,200 steps, seed=42):
               Fresh RawWY-Episodic-8.2M (aux=0) vs Hindsight-Episodic-8.2M (aux=0.05) vs TD384-FP32 ref.
               All routing comparisons (Hindsight-Learned vs Raw-WY vs Random-12.5%) use IDENTICAL
               FIXED validation seeds (set_seed(12345), n_batches=12 @ 4x, n_batches=8 @ 8x).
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
from bench_v13_pillar7c_episodic import _tune_dff, sample_sparse_needle_mqar_batch
from gpu_watchdog import wait_until_healthy
from hindsight_episodic import HindsightEpisodicDeltaNet
from models import count_params
from muon_opt import MuonAdamW
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _fixed_eval(model, va_data, T4: int, T8: int, mode: str, seed: int = 12345) -> dict:
    model.eval()
    prev = model.routing_mode
    model.set_routing_mode(mode)
    set_seed(seed)
    b4 = round(eval_bpb(model, va_data, T4, n_batches=12, batch_size=4), 4)
    set_seed(seed + 1)
    b8 = round(eval_bpb(model, va_data, T8, n_batches=8, batch_size=2), 4)
    model.set_routing_mode(prev)
    return {"bpb_4x": b4, "bpb_8x": b8}


@torch.no_grad()
def _measure_hindsight_recall(model: HindsightEpisodicDeltaNet, va_data: torch.Tensor, T: int = 1024) -> list[dict]:
    model.eval()
    set_seed(12345)
    max_s = len(va_data) - T - 1
    starts = torch.randint(0, max_s, (4,))
    xb = torch.stack([va_data[s : s + T] for s in starts]).to(DEVICE)
    model(xb, compute_recall_stats=True)
    return model.recall_stats()


def run_part8a1_sparse_mqar(steps: int = 1600, seed: int = 42) -> dict:
    print("\n=== Pillar 8A.1: Sparse-Needle Overwrite MQAR (Hindsight-Episodic 12.5%, 2L ~128K) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    n_keys, n_vals = 128, 32
    V_sp = n_keys + n_vals + 1 + 32  # 193
    ep_ff = _tune_dff(lambda ff: HindsightEpisodicDeltaNet(V_sp, d_model=64, n_heads=8, n_layers=2, d_ff=ff, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1), 128_000, 32, 256, 16)
    set_seed(seed)
    model = HindsightEpisodicDeltaNet(
        V_sp, d_model=64, n_heads=8, n_layers=2, d_ff=ep_ff, chunk_size=16,
        ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1, routing_mode="hindsight_learned",
    ).to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        xs, qp, tgt, _ = sample_sparse_needle_mqar_batch(48, 8, 4, 6, 14, n_keys, n_vals, g)
        xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
        lg, aux = model(xs)
        bi = torch.arange(48, device=DEVICE).unsqueeze(1).expand_as(qp)
        loss = F.cross_entropy(lg[bi, qp].reshape(-1, V_sp), tgt.reshape(-1)) + 0.05 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 800 == 0:
            print(f"    [Hindsight-MQAR] step {step+1}/{steps} loss={loss.item():.4f} aux={aux.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    el = time.perf_counter() - t0

    def ev_one(args):
        model.eval()
        gg = torch.Generator().manual_seed(5000 + args[0])
        corr, tot, ow_c, ow_t = 0, 0, 0, 0
        with torch.no_grad():
            for _ in range(8):
                xs, qp, tgt, is_ow = sample_sparse_needle_mqar_batch(32, *args, n_keys, n_vals, gg)
                xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                lg, _ = model(xs)
                bi = torch.arange(32, device=DEVICE).unsqueeze(1).expand_as(qp)
                hit = lg[bi, qp].argmax(-1) == tgt
                corr += hit.sum().item(); tot += tgt.numel()
                ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
        return round(100.0 * corr / tot, 2), round(100.0 * ow_c / max(ow_t, 1), 2)

    row = {"params": n_params, "sec": round(el, 1), "alpha_innovs": model.alpha_innovs(), "ep_gates": model.ep_gates()}
    for lbl, cfg in (("1x", (8, 4, 6, 14)), ("2x", (16, 8, 12, 14)), ("4x", (32, 16, 20, 14)), ("8x", (64, 32, 32, 14))):
        ac, ow = ev_one(cfg)
        row[f"acc_{lbl}"] = ac
        row[f"ow_{lbl}"] = ow
    row["q4ls_4x"] = round(eval_q4_0_ls(model, lambda m: ev_one((32, 16, 20, 14))[0], block_size=32), 2)
    print(
        f"  Hindsight-Episodic(12.5%) | {n_params:6d}p | 1x={row['acc_1x']:.1f}% | 2x={row['acc_2x']:.1f}% | "
        f"4x={row['acc_4x']:.1f}%(ow={row['ow_4x']:.1f}%) | 8x={row['acc_8x']:.1f}%(ow={row['ow_8x']:.1f}%) | "
        f"Q4@4x={row['q4ls_4x']:.1f}% | a_in={row['alpha_innovs']} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def _train_8m(name: str, routing_mode: str, aux_weight: float, tr_data, va_data, steps: int = 1200, seed: int = 42) -> dict:
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    V, T1, T4, T8, micro_bs, grad_accum = 256, 256, 1024, 2048, 8, 2
    max_start = len(tr_data) - T1 - 1

    set_seed(seed)
    model = HindsightEpisodicDeltaNet(
        V, d_model=384, n_heads=8, n_layers=6, d_ff=416, chunk_size=64,
        ep_layers=(2, 5), ep_chunk=16, ep_k_slots=2, routing_mode=routing_mode,
    ).to(DEVICE)
    n_params = count_params(model)
    print(f"\n  [{name}] params={n_params/1e6:.3f}M mode={routing_mode} aux_w={aux_weight}", flush=True)

    opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss_sum, aux_sum = 0.0, 0.0
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (micro_bs,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, aux = model(xb)
                ce = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))
                loss = (ce + aux_weight * aux) / grad_accum
            loss.backward()
            loss_sum += ce.item() / grad_accum
            aux_sum += float(aux.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 300 == 0:
            print(f"    [{name}] step {step+1}/{steps} ce={loss_sum:.4f} aux={aux_sum:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    full = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    fixed_self = _fixed_eval(model, va_data, T4, T8, routing_mode, seed=12345)
    fixed_raw = _fixed_eval(model, va_data, T4, T8, "wy_surprise", seed=12345)
    fixed_rand = _fixed_eval(model, va_data, T4, T8, "random", seed=12345)
    rec = _measure_hindsight_recall(model, va_data, T=T4)

    row = {
        "params": n_params, "sec": round(el, 1), "peak_vram_gb": peak_gb,
        "ep_gates": model.ep_gates(), "alpha_innovs": model.alpha_innovs(),
        "fixed_seed_eval": {"self": fixed_self, "raw_wy": fixed_raw, "random": fixed_rand},
        "hindsight_top2_recall_pct": rec,
        **full,
    }
    print(
        f"  {name:26s} | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | fixed 4x={fixed_self['bpb_4x']:.4f} 8x={fixed_self['bpb_8x']:.4f} "
        f"(raw={fixed_raw['bpb_8x']:.4f}, rand={fixed_rand['bpb_8x']:.4f}) | recall={rec} | Q4={full['q4_4x']:.4f} ({el:.1f}s)",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    mqar = run_part8a1_sparse_mqar()
    tr_data, va_data, _ = load_tinystories_split()
    raw_8m = _train_8m("RawWY-Episodic-8.2M", "wy_surprise", 0.0, tr_data, va_data)
    hs_8m = _train_8m("Hindsight-Episodic-8.2M", "hindsight_learned", 0.05, tr_data, va_data)

    p63 = json.loads(Path(ROOT / "results" / "results_v12_track63a_hadamard_q158.json").read_text(encoding="utf-8"))
    td384 = p63["models"]["TD384-FP32"]

    hs_f = hs_8m["fixed_seed_eval"]["self"]
    rw_f = raw_8m["fixed_seed_eval"]["self"]
    rn_f = hs_8m["fixed_seed_eval"]["random"]
    gates = {
        "lm_8x_le_1.015": hs_f["bpb_8x"] <= 1.015,
        "beats_raw_wy_fixed_seed": (hs_f["bpb_8x"] < rw_f["bpb_8x"]) and (hs_f["bpb_4x"] < rw_f["bpb_4x"]),
        "beats_random_fixed_seed": (hs_f["bpb_8x"] < rn_f["bpb_8x"]) and (hs_f["bpb_4x"] < rn_f["bpb_4x"]),
        "sparse_mqar_4x_8x_ge_90": (mqar["acc_4x"] >= 90.0) and (mqar["acc_8x"] >= 90.0),
    }
    out = {
        "part8a1_sparse_mqar": mqar,
        "part8a2_8m_lm": {
            "RawWY-Episodic-8.2M": raw_8m,
            "Hindsight-Episodic-8.2M": hs_8m,
            "TD384-FP32(Phase6_ref)": {"sec": td384["sec"], "peak_vram_gb": td384["peak_vram_gb"], **td384["master"]},
        },
        "kill_gates": gates,
    }
    Path(ROOT / "results" / "results_v15_pillar8a_hindsight.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v15_pillar8a_hindsight.json | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
