"""Phase 4 Track 4C.1: Hybrid TrueDense-k1 + 1 Nonlinear Riemannian-TTT Layer.

Compares:
  1. Extreme 4x-8x Overwrite MQAR (~84K params, 1,600 steps): 2 TrueDense + 1 Riemannian-TTT vs TrueDense-k1.
  2. ~8.3M TinyStoriesV2 (6L: 5 TrueDense-k1 + 1 Riemannian-TTT, Muon 0.003, 1,200 steps): speed, accuracy,
     quantization, and deconfounded 64K OOD live-vs-frozen adaptation delta!
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v5_scale import load_offline_english_prose
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split
from bench_v9_pillar1 import evaluate_full
from gpu_watchdog import wait_until_healthy
from hybrid_ttt import HybridTrueDenseTTT
from models import count_params
from muon_opt import MuonAdamW
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def run_mqar(seed: int = 42) -> dict:
    print("\n=== PART 4C.1a: Extreme 4x-8x Overwrite MQAR (TrueDense-k1 vs 2:1 Hybrid TrueDense+TTT) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    n_keys, n_vals = 128, 32
    V = n_keys + n_vals + 1  # 161, matching Pillar 2
    steps = 1600
    specs = [
        ("TrueDense-k1(3L)", lambda: CleanKroneckerDeltaNet(V, 48, 1, 4, n_layers=3, ff_expand=1.78, chunk_size=16)),
        ("Hybrid-2TD+1TTT",  lambda: HybridTrueDenseTTT(V, d_model=48, n_heads=4, n_layers=3, ttt_layers=(1,), d_sphere=12, ttt_expand=2.0, ff_expand=1.6, chunk_size=16)),
    ]
    # Print matched parameter counts before training
    p_counts = {nm: count_params(ctor()) for nm, ctor in specs}
    print(f"  Param check: {p_counts}", flush=True)

    out = {}
    for name, ctor in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)
        t0 = time.time()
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
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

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
                    corr += hit.sum().item()
                    tot += tgt.numel()
                    ow_c += hit[is_ow].sum().item()
                    ow_t += is_ow.sum().item()
            return round(100.0 * corr / max(tot, 1), 2), round(100.0 * ow_c / max(ow_t, 1), 2)

        a1, o1 = ev_ow(12, 6, 8)
        a2, o2 = ev_ow(24, 12, 16)
        a4, o4 = ev_ow(48, 24, 32)
        a6, o6 = ev_ow(72, 36, 48)
        a8, o8 = ev_ow(96, 48, 64)
        q4 = eval_q4_0_ls(model, lambda m: ev_ow(48, 24, 32)[0], block_size=32)
        out[name] = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x": a1, "ow_1x": o1, "acc_2x": a2, "ow_2x": o2,
            "acc_4x": a4, "ow_4x": o4, "acc_6x": a6, "ow_6x": o6,
            "acc_8x": a8, "ow_8x": o8, "q4ls_4x": round(q4, 2),
        }
        print(
            f"  {name:18s} | {n_params:6d}p | 1x={a1}% | 2x={a2}% | 4x={a4}%(ow={o4}%) | "
            f"6x={a6}% | 8x={a8}%(ow={o8}%) | Q4@4x={q4:.2f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()
    return out


def eval_64k_stream(model, data_t: torch.Tensor, freeze_fast: bool) -> dict:
    model.eval()
    win = 4096
    n_win = 16
    st = [None] * model.n_layers
    win_bpbs = []
    with torch.no_grad():
        for i in range(n_win):
            seg = data_t[i * win : (i + 1) * win + 1].unsqueeze(0).to(DEVICE)
            x, y = seg[:, :-1], seg[:, 1:]
            lg, st = model(x, stream_state=st, freeze_fast_weights=freeze_fast)
            nll = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)).item()
            win_bpbs.append(round(nll / 0.6931471805599453, 4))
    max_norm_err = 0.0
    for idx in model.ttt_layers:
        if st[idx] is not None:
            ttt_st, _ = st[idx]
            Wg, Wu, Wd_aug, _, _, _ = ttt_st
            for w in (Wg, Wu, Wd_aug):
                max_norm_err = max(max_norm_err, (w.norm(dim=-1) - 1.0).abs().max().item())
    return {
        "linear_window_reset": True,
        "first_4k": win_bpbs[0],
        "first_16k": round(sum(win_bpbs[:4]) / 4, 4),
        "last_16k": round(sum(win_bpbs[-4:]) / 4, 4),
        "delta_last16k_vs_first4k": round(sum(win_bpbs[-4:]) / 4 - win_bpbs[0], 4),
        "overall_64k": round(sum(win_bpbs) / len(win_bpbs), 4),
        "final_fast_weight_norm_err": float(f"{max_norm_err:.2e}"),
        "win_bpbs_4k": win_bpbs,
    }


def run_8m_hybrid(seed: int = 42) -> dict:
    print("\n=== PART 4C.1b: ~8.3M 5:1 Hybrid TrueDense-k1 + Riemannian-TTT on TinyStoriesV2 (Muon 0.003) ===", flush=True)
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    tr_data, va_data, _ = load_tinystories_split()
    _, ood_va, _ = load_offline_english_prose()

    V, T1, T4, T8, steps, micro_bs, grad_accum = 256, 256, 1024, 2048, 1200, 8, 2
    max_start = len(tr_data) - T1 - 1

    set_seed(seed)
    model = HybridTrueDenseTTT(
        vocab_size=V, d_model=368, n_heads=8, n_layers=6, ttt_layers=(3,),
        d_sphere=23, ttt_expand=1.5, ff_expand=1.55, chunk_size=32,
    ).to(DEVICE)
    n_params = count_params(model)
    opt = MuonAdamW(model, lr_muon=0.003, lr_adamw=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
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
            print(f"    [Hybrid-5TD+1TTT-8M] step {step+1}/{steps} loss={loss_sum:.4f} ({time.time()-t0:.1f}s)", flush=True)
    el = time.time() - t0
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    metrics = evaluate_full(model, va_data, T1=T1, T4=T4, T8=T8)
    id_live = eval_64k_stream(model, va_data, freeze_fast=False)
    id_froz = eval_64k_stream(model, va_data, freeze_fast=True)
    ood_live = eval_64k_stream(model, ood_va, freeze_fast=False)
    ood_froz = eval_64k_stream(model, ood_va, freeze_fast=True)
    out = {
        "params": n_params, "sec": round(el, 1), "peak_vram_gb": peak_gb,
        **metrics,
        "id_64k_live": id_live,
        "id_64k_frozen": id_froz,
        "id_64k_live_vs_frozen_delta": round(id_live["overall_64k"] - id_froz["overall_64k"], 4),
        "ood_64k_live": ood_live,
        "ood_64k_frozen": ood_froz,
        "ood_64k_live_vs_frozen_delta": round(ood_live["overall_64k"] - ood_froz["overall_64k"], 4),
    }
    print(
        f"  Hybrid-5TD+1TTT-8M | {n_params/1e6:.3f}M | VRAM={peak_gb:.2f}GB | {el:.1f}s | "
        f"1x={metrics['bpb_1x_256']:.4f} | 4x={metrics['bpb_4x_1024']:.4f} | 8x={metrics['bpb_8x_2048']:.4f} | "
        f"Q4={metrics['q4_4x']:.4f} | Q2={metrics['q2_4x']:.4f} | "
        f"ID64K={id_live['overall_64k']} vs {id_froz['overall_64k']} ({out['id_64k_live_vs_frozen_delta']:+.4f}) | "
        f"OOD64K={ood_live['overall_64k']} vs {ood_froz['overall_64k']} ({out['ood_64k_live_vs_frozen_delta']:+.4f}) | "
        f"norm_err={ood_live['final_fast_weight_norm_err']:.2e}",
        flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return out


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    out = {
        "part4c1a_overwrite_mqar": run_mqar(),
        "part4c1b_8m_hybrid": run_8m_hybrid(),
    }
    Path("results_v10_track4c.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v10_track4c.json", flush=True)


if __name__ == "__main__":
    main()
