"""Phase 3 Pillar 2 Benchmark: Riemannian-TTT (Nonlinear Self-Modifying Fast-Weight Brain).

Tests all Pillar 2 invariants and kill-gates:
  - Part 2A: 1,000,000-token exact oblique-sphere norm stability test (zero inner-loop LayerNorm).
  - Part 2B: Extreme 4x-8x Dynamic Overwrite MQAR (n_keys=128, n_vals=32; 1x=18w -> 8x=144w)
             comparing matched ~80K-param Riemannian-TTT vs GeoSphere-k2 vs Kronecker-k3.
  - Part 2C: Live perplexity drop across unseen 64K continuous byte streams (in-domain TinyStoriesV2
             AND domain-shift held-out English technical prose) with FROZEN slow weights, comparing:
             (1) Riemannian-TTT (live online updates ON),
             (2) Riemannian-TTT (fast weights FROZEN ablation),
             (3) Linear GeoSphere-k2 (exact carry-state continuous 64K stream).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import DEVICE, set_seed
from bench_v3_algo import sample_overwrite_mqar_batch
from bench_v5_scale import load_offline_english_prose
from bench_v7_audit import CleanKroneckerDeltaNet
from bench_v8_round2 import load_tinystories_split
from geospin import GeoSphereDelta
from models import count_params
from riemannian_ttt import RiemannianTTTDelta, oblique_geodesic_step
from so3_v2 import eval_q4_0_ls

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def chunked_delta_with_state(q, k, v, beta, eta, chi_init=None, chunk_size=32):
    """Exact chunked WY Delta-Rule carrying chi across arbitrary-length streaming segments."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad), value=1.0)
        eta = F.pad(eta, (0, pad), value=0.0)
    T_pad = q.shape[2]
    n_chunks = T_pad // chunk_size
    L = chunk_size
    device = q.device

    q_c = q.float().view(B, H, n_chunks, L, Dk)
    k_c = k.float().view(B, H, n_chunks, L, Dk)
    v_c = v.float().view(B, H, n_chunks, L, Dv)
    b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0 - 1e-5)
    e_c = eta.float().view(B, H, n_chunks, L)

    log_P = torch.cumsum(torch.log(b_c), dim=-1)
    P = torch.exp(log_P)
    tril_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
    strict_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
    diff = (log_P.unsqueeze(-1) - log_P.unsqueeze(-2)).clamp(max=0.0)
    gamma_tril = torch.exp(diff) * tril_mask
    gamma_strict = torch.exp(diff) * strict_mask
    eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, 1, L, L)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    M = eye + e_c.unsqueeze(-1) * gamma_strict * kk
    rhs = torch.cat([(e_c * P).unsqueeze(-1) * k_c, e_c.unsqueeze(-1) * v_c], dim=-1)
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    W, U0 = sol.split([Dk, Dv], dim=-1)
    qk_g = torch.matmul(q_c, k_c.transpose(-1, -2)) * gamma_tril
    p_end = P[..., -1:].unsqueeze(-1)
    k_scaled = k_c * torch.exp((log_P[..., -1:] - log_P).clamp(max=0.0)).unsqueeze(-1)

    chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=torch.float32) if chi_init is None else chi_init.clone()
    U_list, chi_list = [], []
    for c in range(n_chunks):
        chi_list.append(chi)
        uc = U0[:, :, c] - torch.matmul(W[:, :, c], chi.transpose(-1, -2))
        U_list.append(uc)
        chi = p_end[:, :, c] * chi + torch.matmul(uc.transpose(-1, -2), k_scaled[:, :, c])
    U_all = torch.stack(U_list, dim=2)
    chi_all = torch.stack(chi_list, dim=2)
    o = (P.unsqueeze(-1) * torch.matmul(q_c, chi_all.transpose(-1, -2)) + torch.matmul(qk_g, U_all))
    return o.reshape(B, H, T_pad, Dv)[:, :, :T], chi


@torch.no_grad()
def eval_geosphere_64k_stream(model: GeoSphereDelta, stream_bytes: torch.Tensor, win_size: int = 4096) -> dict:
    """Evaluate exact continuous 64K byte stream bpb on GeoSphereDelta carrying (hist, chi) across windows."""
    model.eval()
    n_tot = len(stream_bytes) - 1
    n_wins = n_tot // win_size
    states = [(None, None) for _ in model.blocks]
    win_bpbs = []

    for wi in range(n_wins):
        s0 = wi * win_size
        xb = stream_bytes[s0 : s0 + win_size].unsqueeze(0).to(DEVICE)
        yb = stream_bytes[s0 + 1 : s0 + win_size + 1].unsqueeze(0).to(DEVICE)
        m = model.init_state(xb)
        new_states = []
        for idx, blk in enumerate(model.blocks):
            hist_in, chi_in = states[idx]
            B, T, K, C = m.shape
            H, G, Dh, D = blk.H, blk.G, blk.Dh, blk.D
            x_in = m * blk.rms_scale
            if hist_in is not None:
                x_ext = torch.cat([hist_in * blk.rms_scale, x_in], dim=1)
                mt = x_in
                for tau in range(1, blk.conv_k):
                    mt = mt + blk.conv_taps[tau - 1].view(1, 1, K, C) * x_ext[:, blk.conv_k - 1 - tau : blk.conv_k - 1 - tau + T]
                x_lag1 = x_ext[:, blk.conv_k - 2 : blk.conv_k - 2 + T]
            else:
                mt = x_in
                for tau in range(1, blk.conv_k):
                    mt = mt + blk.conv_taps[tau - 1].view(1, 1, K, C) * F.pad(x_in[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
                x_lag1 = F.pad(x_in[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0)

            mt_flat = mt.reshape(B, T, D)
            beta = torch.sigmoid(blk.beta_head(mt_flat)).transpose(1, 2).clamp(0.05, 0.999)
            eta = (2.0 * torch.sigmoid(blk.eta_head(mt_flat))).transpose(1, 2).clamp(0.01, 1.99)
            q, k, v = F.linear(mt, blk.w_qkv).chunk(3, dim=-1)
            qh = F.normalize(q.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
            kh = F.normalize(k.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
            vh = v.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh)
            o, chi_out = chunked_delta_with_state(qh, kh, vh, beta, eta, chi_init=chi_in, chunk_size=32)
            o = o.view(B, H, T, K, G).permute(0, 2, 3, 1, 4).reshape(B, T, K, C)
            u1 = F.linear(o, blk.w_o) + (F.linear(x_lag1, blk.w_lag1) if blk.use_lag1 else 0.0)
            new_hist = m[:, -(blk.conv_k - 1) :].detach()
            m = blk._geo_step(m, u1 / blk.rms_scale, blk.raw_eta_hop)
            g, val = F.linear(m * blk.rms_scale, blk.w_gv).chunk(2, dim=-1)
            u2 = F.linear(F.silu(g + blk.ff_bias.view(1, 1, K, -1)) * val, blk.w_ff_o)
            m = blk._geo_step(m, u2 / blk.rms_scale, blk.raw_eta_ffn)
            new_states.append((new_hist, chi_out))
        states = new_states
        logits = model.readout_from_flat((m * model.rms_scale).reshape(1, win_size, -1))
        nll = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1)).item()
        win_bpbs.append(round(nll / math.log(2.0), 4))

    first_4k = win_bpbs[0]
    first_16k = sum(win_bpbs[:4]) / 4.0
    last_16k = sum(win_bpbs[-4:]) / 4.0
    return {
        "win_bpbs_4k": win_bpbs,
        "first_4k": round(first_4k, 4),
        "first_16k": round(first_16k, 4),
        "last_16k": round(last_16k, 4),
        "delta_last16k_vs_first4k": round(last_16k - first_4k, 4),
        "delta_last16k_vs_first16k": round(last_16k - first_16k, 4),
        "overall_64k": round(sum(win_bpbs) / len(win_bpbs), 4),
    }


@torch.no_grad()
def eval_ttt_64k_stream(model: RiemannianTTTDelta, stream_bytes: torch.Tensor, win_size: int = 4096, freeze_fast: bool = False) -> dict:
    """Evaluate continuous 64K byte stream bpb on Riemannian-TTT with frozen slow weights."""
    model.eval()
    n_tot = len(stream_bytes) - 1
    n_wins = n_tot // win_size
    st = [(None, None) for _ in model.blocks]
    win_bpbs = []

    for wi in range(n_wins):
        s0 = wi * win_size
        xb = stream_bytes[s0 : s0 + win_size].unsqueeze(0).to(DEVICE)
        yb = stream_bytes[s0 + 1 : s0 + win_size + 1].unsqueeze(0).to(DEVICE)
        logits, st = model(xb, stream_state=st, freeze_fast_weights=freeze_fast)
        nll = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1)).item()
        win_bpbs.append(round(nll / math.log(2.0), 4))

    # Measure final fast-weight oblique sphere norm error after 64K continuous bytes
    max_norm_err = 0.0
    for ttt_st, _ in st:
        if ttt_st is not None:
            Wg, Wu, Wd_aug, _, _, _ = ttt_st
            for w in (Wg, Wu, Wd_aug):
                max_norm_err = max(max_norm_err, (w.norm(dim=-1) - 1.0).abs().max().item())

    first_4k = win_bpbs[0]
    first_16k = sum(win_bpbs[:4]) / 4.0
    last_16k = sum(win_bpbs[-4:]) / 4.0
    return {
        "win_bpbs_4k": win_bpbs,
        "first_4k": round(first_4k, 4),
        "first_16k": round(first_16k, 4),
        "last_16k": round(last_16k, 4),
        "delta_last16k_vs_first4k": round(last_16k - first_4k, 4),
        "delta_last16k_vs_first16k": round(last_16k - first_16k, 4),
        "overall_64k": round(sum(win_bpbs) / len(win_bpbs), 4),
        "final_fast_weight_norm_err": float(f"{max_norm_err:.2e}"),
    }


def run_part2a_1m_stability() -> dict:
    """Verify exact oblique-sphere norm preservation over 1,000,000 tokens (62,500 chunks of 16)."""
    print("\n=== PART 2A: 1,000,000-Token Oblique-Sphere Norm Stability Stress Test ===", flush=True)
    torch.manual_seed(0)
    Wg = F.normalize(torch.randn(1, 4, 32, 16, device=DEVICE), dim=-1)
    Wu = F.normalize(torch.randn(1, 4, 32, 16, device=DEVICE), dim=-1)
    Wd = F.normalize(torch.randn(1, 4, 16, 33, device=DEVICE), dim=-1)
    Mg, Mu, Md = torch.zeros_like(Wg), torch.zeros_like(Wu), torch.zeros_like(Wd)
    eta = torch.full((1, 4, 1, 1), 0.25, device=DEVICE)
    mu = torch.full((1, 4, 1, 1), 0.85, device=DEVICE)

    checkpoints = {}
    t0 = time.time()
    with torch.no_grad():
        for step in range(1, 62501):  # 62,500 chunks x 16 tokens = 1,000,000 tokens!
            Wg, Mg = oblique_geodesic_step(Wg, torch.randn_like(Wg) * 2.0, Mg, eta, mu)
            Wu, Mu = oblique_geodesic_step(Wu, torch.randn_like(Wu) * 2.0, Mu, eta, mu)
            Wd, Md = oblique_geodesic_step(Wd, torch.randn_like(Wd) * 2.0, Md, eta, mu)
            if step in (6250, 31250, 62500):
                toks = step * 16
                err = max(
                    (Wg.norm(dim=-1) - 1.0).abs().max().item(),
                    (Wu.norm(dim=-1) - 1.0).abs().max().item(),
                    (Wd.norm(dim=-1) - 1.0).abs().max().item(),
                )
                finite = bool(torch.isfinite(Wg).all() and torch.isfinite(Wu).all() and torch.isfinite(Wd).all())
                checkpoints[f"tokens_{toks}"] = {"max_norm_err": float(f"{err:.2e}"), "finite": finite}
                print(f"  {toks:9d} tokens | max_norm_err={err:.2e} | finite={finite} ({time.time()-t0:.1f}s)", flush=True)
    return checkpoints


def run_part2b_extreme_overwrite_mqar(steps: int = 1600, seed: int = 42) -> dict:
    """Extreme 4x-8x Dynamic Overwrite MQAR (n_keys=128, n_vals=32 -> 1x=18w up to 8x=144w)."""
    print("\n=== PART 2B: Extreme 4x-8x Dynamic Overwrite MQAR (Matched ~85K Slow Params) ===", flush=True)
    n_keys, n_vals = 128, 32
    V = n_keys + n_vals + 1  # 161

    specs = [
        ("GeoSphere-k2(linear)",     lambda: GeoSphereDelta(V, 48, 2, 8, d_sphere=12, n_layers=2, ff_expand=2.05, chunk_size=16)),
        ("Kronecker-k3(linear)",     lambda: CleanKroneckerDeltaNet(V, 40, 3, 8, n_layers=2, ff_expand=2.70, chunk_size=16)),
        ("Riemannian-TTT(2xSwiGLU)", lambda: RiemannianTTTDelta(V, 40, 2, 4, d_sphere=10, n_layers=2, ttt_expand=2.5, ff_expand=1.40, chunk_size=16)),
        ("Riemannian-TTT(4xSwiGLU)", lambda: RiemannianTTTDelta(V, 32, 2, 4, d_sphere=8,  n_layers=2, ttt_expand=4.0, ff_expand=1.35, chunk_size=16)),
    ]

    results = {}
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
                    corr += hit.sum().item(); tot += tgt.numel()
                    ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
            return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

        a1, ow1 = ev_ow(12, 6, 8)
        a2, ow2 = ev_ow(24, 12, 16)
        a4, ow4 = ev_ow(48, 24, 32)
        a6, ow6 = ev_ow(72, 36, 48)
        a8, ow8 = ev_ow(96, 48, 64)
        aq4 = eval_q4_0_ls(model, lambda m: ev_ow(48, 24, 32)[0], block_size=32)

        row = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x": round(a1, 2), "ow_1x": round(ow1, 2),
            "acc_2x": round(a2, 2), "ow_2x": round(ow2, 2),
            "acc_4x": round(a4, 2), "ow_4x": round(ow4, 2),
            "acc_6x": round(a6, 2), "ow_6x": round(ow6, 2),
            "acc_8x": round(a8, 2), "ow_8x": round(ow8, 2),
            "q4ls_4x": round(aq4, 2),
        }
        results[name] = row
        print(
            f"  {name:25s} | {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%) | "
            f"6x={a6:5.1f}% | 8x={a8:5.1f}%(ow={ow8:4.1f}%) | Q4@4x={aq4:5.1f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()
    return results


def run_part2c_live_64k_stream(steps: int = 700, seed: int = 42) -> dict:
    """Train matched ~1.15M GeoSphere-k2 & Riemannian-TTT on TinyStoriesV2, freeze slow weights, test 64K streams."""
    print("\n=== PART 2C: Unseen 64K Continuous Byte Stream Live Adaptation (Frozen Slow Weights) ===", flush=True)
    tr_ts, va_ts, _ = load_tinystories_split()
    _, va_prose, _ = load_offline_english_prose()

    stream_indomain = va_ts[: 65536 + 1]
    stream_ood_prose = va_prose[: 65536 + 1]
    V, T1, batch_size = 256, 256, 16
    max_start = len(tr_ts) - T1 - 1

    specs = [
        ("GeoSphere-k2-1.15M(linear)", lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=4, ff_expand=2.26, chunk_size=32)),
        ("Riemannian-TTT-1.15M",       lambda: RiemannianTTTDelta(V, 128, 2, 4, d_sphere=16, n_layers=4, ttt_expand=1.5, ff_expand=1.40, chunk_size=16)),
    ]

    results = {}
    for name, ctor in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()
        model.train()
        for step in range(steps):
            starts = torch.randint(0, max_start, (batch_size,))
            xb = torch.stack([tr_ts[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_ts[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 350 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0

        if isinstance(model, RiemannianTTTDelta):
            in_on = eval_ttt_64k_stream(model, stream_indomain, freeze_fast=False)
            in_frz = eval_ttt_64k_stream(model, stream_indomain, freeze_fast=True)
            ood_on = eval_ttt_64k_stream(model, stream_ood_prose, freeze_fast=False)
            ood_frz = eval_ttt_64k_stream(model, stream_ood_prose, freeze_fast=True)
            row = {
                "params": n_params, "train_sec": round(el, 1),
                "indomain_64k_live_on": in_on,
                "indomain_64k_frozen_ablation": in_frz,
                "ood_prose_64k_live_on": ood_on,
                "ood_prose_64k_frozen_ablation": ood_frz,
            }
            print(
                f"  {name:26s} ({n_params/1e6:.3f}M, {el:.1f}s)\n"
                f"    In-Domain 64K | ON:  first4K={in_on['first_4k']:.4f} -> last16K={in_on['last_16k']:.4f} (d={in_on['delta_last16k_vs_first4k']:+.4f}) | "
                f"FROZEN: overall={in_frz['overall_64k']:.4f} | norm_err={in_on['final_fast_weight_norm_err']:.2e}\n"
                f"    OOD Prose 64K | ON:  first4K={ood_on['first_4k']:.4f} -> last16K={ood_on['last_16k']:.4f} (d={ood_on['delta_last16k_vs_first4k']:+.4f}) | "
                f"FROZEN: overall={ood_frz['overall_64k']:.4f} | norm_err={ood_on['final_fast_weight_norm_err']:.2e}",
                flush=True,
            )
        else:
            in_lin = eval_geosphere_64k_stream(model, stream_indomain)
            ood_lin = eval_geosphere_64k_stream(model, stream_ood_prose)
            row = {
                "params": n_params, "train_sec": round(el, 1),
                "indomain_64k_live_on": in_lin,
                "ood_prose_64k_live_on": ood_lin,
            }
            print(
                f"  {name:26s} ({n_params/1e6:.3f}M, {el:.1f}s)\n"
                f"    In-Domain 64K | LIN: first4K={in_lin['first_4k']:.4f} -> last16K={in_lin['last_16k']:.4f} (d={in_lin['delta_last16k_vs_first4k']:+.4f})\n"
                f"    OOD Prose 64K | LIN: first4K={ood_lin['first_4k']:.4f} -> last16K={ood_lin['last_16k']:.4f} (d={ood_lin['delta_last16k_vs_first4k']:+.4f})",
                flush=True,
            )
        results[name] = row
        del model, opt, sched
        torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["check", "all"], default="all")
    args = ap.parse_args()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    from riemannian_ttt import self_check
    self_check()
    if args.part == "check":
        return
    out = {
        "part2a_1m_stability": run_part2a_1m_stability(),
        "part2b_extreme_overwrite_mqar": run_part2b_extreme_overwrite_mqar(),
        "part2c_live_64k_stream": run_part2c_live_64k_stream(),
    }
    Path("results_v9_pillar2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v9_pillar2.json", flush=True)


if __name__ == "__main__":
    main()
