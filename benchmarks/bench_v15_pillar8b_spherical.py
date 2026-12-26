"""Phase 8 Pillar 8B Benchmark: Spherical-Cap Geodesic Branch-and-Bound Index.

  - Part 8B.1: Dimensionality & Scale Stress (Dk in {8, 32, 48, 64}, M in {2048, 8192}, clustered +
               isotropic unit keys on CPU). Compares contiguous vectorized flat brute-force,
               7C MinMaxEpisodicIndex, and 8B SphericalCapIndex on UB_violations, parity_err,
               pruned_pct, ms/query, speedup, cap fill, and true dot-product reduction.
  - Part 8B.2: Live 16K (50 needles + 15 overwrites) AND 64K (100 needles + 30 overwrites) needle
               retrieval on 3 trained Delta-Episodic(WY-12.5%) models:
               Dh8_default, Dh32_default, and Dh32_sharp (raw_ep_scale=24, null_logit=12).
"""

from __future__ import annotations

import json
import math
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
from bench_v13_pillar7c_episodic import _tune_dff, sample_sparse_needle_mqar_batch
from episodic_delta import EpisodicDeltaNet, MinMaxEpisodicIndex
from gpu_watchdog import wait_until_healthy
from models import count_params
from spherical_index import SphericalCapIndex
from triton_wy import extract_u_tokens, triton_wy_build_state, triton_wy_readout


@torch.no_grad()
def flat_bruteforce(
    K_flat: torch.Tensor,
    V_flat: torch.Tensor,
    ls_flat: torch.Tensor,
    q: torch.Tensor,
    ep_scale: torch.Tensor,
    null_logit: torch.Tensor,
) -> torch.Tensor:
    """Fair vectorized flat brute-force reference via batched matmul.

    Args:
        K_flat: (H, M, Dk) unit keys
        V_flat: (H, M, Dv) values
        ls_flat: (H, M) cumulative log-survival
        q: (H, Dk) query vectors
        ep_scale: (H,)
        null_logit: (H,)
    """
    if K_flat.shape[1] == 0:
        return torch.zeros(q.shape[0], V_flat.shape[-1], device=q.device, dtype=q.dtype)
    qf = F.normalize(q.float(), dim=-1, eps=1e-6)
    dots = torch.bmm(K_flat, qf.unsqueeze(-1)).squeeze(-1)  # (H, M)
    sc = ep_scale.unsqueeze(-1) * dots + ls_flat
    sc_aug = torch.cat([sc, null_logit.unsqueeze(-1)], dim=-1)
    w = torch.softmax(sc_aug, dim=-1)[:, :-1]
    out = torch.bmm(w.unsqueeze(1), V_flat).squeeze(1)
    return out.to(q.dtype)


@torch.no_grad()
def _count_ub_violations(sc: SphericalCapIndex, qs: list[torch.Tensor], n_check: int = 16) -> int:
    """Untimed vectorized upper-bound audit over up to n_check queries."""
    viol = 0
    for q in qs[:n_check]:
        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        ubs = sc.block_upper_bounds(qf)
        for h in range(sc.H):
            C = sc.n_caps[h]
            if C == 0:
                continue
            mask = sc._slot_arange < sc.counts[h][:C].unsqueeze(1)
            dots = torch.matmul(sc.keys[h][:C], qf[h]).masked_fill(~mask, float("-inf"))
            true_max = dots.max(dim=1).values
            viol += int((ubs[h] + 1e-6 < true_max).sum().item())
    return viol


def _build_minmax_from_flat(
    K_flat: torch.Tensor,
    V_flat: torch.Tensor,
    ls_flat: torch.Tensor,
    block_size: int = 16,
) -> MinMaxEpisodicIndex:
    """Construct MinMaxEpisodicIndex identically from precomputed final log-survival tensors."""
    H, M, Dk = K_flat.shape
    Dv = V_flat.shape[-1]
    mm = MinMaxEpisodicIndex(H, Dk, Dv, block_size=block_size, device=K_flat.device)
    n_full = M // block_size
    for bi in range(n_full):
        s = bi * block_size
        e = s + block_size
        mm._seal_block(K_flat[:, s:e], V_flat[:, s:e], ls_flat[:, s:e])
    for i in range(n_full * block_size, M):
        mm._pend_k.append(K_flat[:, i].detach().clone())
        mm._pend_v.append(V_flat[:, i].detach().clone())
        mm._pend_ls.append(ls_flat[:, i].detach().clone())
    mm.total_slots = M
    return mm


def _bench_index_synth(
    dk: int,
    n_slots: int,
    mode: str,
    n_queries: int = 128,
    seed: int = 42,
    ep_scale_val: float = 32.0,
    margin_logits: float = 18.0,
) -> dict:
    torch.manual_seed(seed)
    H = 4
    es = torch.full((H,), ep_scale_val, dtype=torch.float32)
    nl = torch.full((H,), 0.5, dtype=torch.float32)

    if mode in ("tight_clustered", "clustered"):
        n_cl = max(16, n_slots // 16)
        k_noise = (0.15 if mode == "tight_clustered" else 0.40) / math.sqrt(dk)
        q_noise = (0.10 if mode == "tight_clustered" else 0.25) / math.sqrt(dk)
        centers = F.normalize(torch.randn(H, n_cl, dk), dim=-1)
        idx_map = torch.arange(n_slots) % n_cl
        K_flat = F.normalize(centers[:, idx_map] + k_noise * torch.randn(H, n_slots, dk), dim=-1)
        V_flat = torch.randn(H, n_slots, dk)
        qs = [F.normalize(centers[:, i % n_cl] + q_noise * torch.randn(H, dk), dim=-1) for i in range(n_queries)]
    else:
        K_flat = F.normalize(torch.randn(H, n_slots, dk), dim=-1)
        V_flat = torch.randn(H, n_slots, dk)
        qs = [F.normalize(K_flat[:, (i * 17) % n_slots] + (0.25 / math.sqrt(dk)) * torch.randn(H, dk), dim=-1) for i in range(n_queries)]

    ls_flat = torch.zeros(H, n_slots, dtype=torch.float32)
    mm = _build_minmax_from_flat(K_flat, V_flat, ls_flat, block_size=16)

    sc = SphericalCapIndex(H, dk, dk, max_cap_size=16, split_cos_thresh=0.60 if dk >= 16 else 0.70)
    for si in range(n_slots):
        sc.append_slot(K_flat[:, si], V_flat[:, si], 0.0, 12.0, 0.75, prune_writes=False)

    # Untimed UB audit strictly outside timing loops
    sc_viol = _count_ub_violations(sc, qs, n_check=16)

    # 1. Fair vectorized flat brute-force timing (1 warmup)
    _ = flat_bruteforce(K_flat, V_flat, ls_flat, qs[0], es, nl)
    t0 = time.perf_counter()
    bf_outs = [flat_bruteforce(K_flat, V_flat, ls_flat, q, es, nl) for q in qs]
    bf_ms = 1000.0 * (time.perf_counter() - t0) / n_queries

    # 2. MinMaxEpisodicIndex timing (1 warmup)
    _ = mm.query_pruned(qs[0], es, nl, margin_logits=margin_logits)
    mm_ev, mm_tot, mm_outs = 0, 0, []
    t0 = time.perf_counter()
    for q in qs:
        o_m, e1, t1 = mm.query_pruned(q, es, nl, margin_logits=margin_logits)
        mm_ev += e1
        mm_tot += t1
        mm_outs.append(o_m)
    mm_ms = 1000.0 * (time.perf_counter() - t0) / n_queries
    mm_err = max(float((o_m - ref).abs().max().item()) for o_m, ref in zip(mm_outs, bf_outs))

    # 3. SphericalCapIndex timing (1 warmup)
    _ = sc.query_pruned(qs[0], es, nl, margin_logits=margin_logits)
    sc_ev, sc_tot, sc_slots_eval, sc_outs = 0, 0, 0, []
    t0 = time.perf_counter()
    for q in qs:
        o_s, e1, t1 = sc.query_pruned(q, es, nl, margin_logits=margin_logits)
        sc_ev += e1
        sc_tot += t1
        sc_slots_eval += sc.last_slots_eval
        sc_outs.append(o_s)
    sc_ms = 1000.0 * (time.perf_counter() - t0) / n_queries
    sc_err = max(float((o_s - ref).abs().max().item()) for o_s, ref in zip(sc_outs, bf_outs))

    mean_caps = sum(sc.n_caps) / H
    mean_tot_caps = sc_tot / n_queries
    mean_tot_slots_eval = sc_slots_eval / n_queries
    dot_red_x = (H * n_slots) / max(mean_tot_caps + mean_tot_slots_eval, 1e-6)

    return {
        "dk": dk,
        "slots": n_slots,
        "dist": mode,
        "bf_ms": round(bf_ms, 3),
        "minmax_pruned_pct": round(100.0 * (1.0 - mm_ev / max(mm_tot, 1)), 2),
        "minmax_ms": round(mm_ms, 3),
        "minmax_err": float(f"{mm_err:.2e}"),
        "sph_pruned_pct": round(100.0 * (1.0 - sc_ev / max(sc_tot, 1)), 2),
        "sph_ms": round(sc_ms, 3),
        "sph_speedup_vs_bf": round(bf_ms / max(sc_ms, 1e-6), 2),
        "sph_parity_err": float(f"{sc_err:.2e}"),
        "sph_ub_violations": sc_viol,
        "sph_mean_caps": round(mean_caps, 1),
        "sph_mean_cap_fill": round(n_slots / max(mean_caps, 1e-6), 2),
        "sph_true_dot_reduction_x": round(dot_red_x, 2),
    }


def _train_sparse_ep_model(
    d_model: int,
    n_heads: int,
    target_p: int = 128_000,
    steps: int = 1000,
    seed: int = 42,
    init_raw_ep_scale: float | None = None,
    init_null_logit: float | None = None,
    label: str = "",
):
    wait_until_healthy(max_temp=82.0, cool_temp=75.0, min_free_ram_gb=1.2)
    deltaspin.USE_TRITON_WY = True
    n_keys, n_vals = 128, 32
    V_sp = n_keys + n_vals + 1 + 32
    ep_ff = _tune_dff(
        lambda ff: EpisodicDeltaNet(
            V_sp, d_model=d_model, n_heads=n_heads, n_layers=2, d_ff=ff,
            chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1,
        ),
        target_p, 32, 256, 16,
    )
    set_seed(seed)
    model = EpisodicDeltaNet(
        V_sp, d_model=d_model, n_heads=n_heads, n_layers=2, d_ff=ep_ff, chunk_size=16,
        ep_layers=(0, 1), ep_chunk=8, ep_k_slots=1, routing_mode="wy_surprise",
    ).to(DEVICE)
    if init_raw_ep_scale is not None or init_null_logit is not None:
        for blk in model.blocks:
            if blk.use_episodic:
                if init_raw_ep_scale is not None:
                    blk.raw_ep_scale.data.fill_(init_raw_ep_scale)
                if init_null_logit is not None:
                    blk.null_logit.data.fill_(init_null_logit)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        xs, qp, tgt, _ = sample_sparse_needle_mqar_batch(48, 8, 4, 6, 14, n_keys, n_vals, g)
        xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
        lg = model(xs)[0]
        bi = torch.arange(48, device=DEVICE).unsqueeze(1).expand_as(qp)
        loss = F.cross_entropy(lg[bi, qp].reshape(-1, V_sp), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            tag = label or f"d={d_model} H={n_heads}"
            print(f"    [Train {tag}] step {step+1}/{steps} loss={loss.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return model.eval(), count_params(model)


@torch.no_grad()
def _exact_episodic_gpu_and_final_ls(
    blk,
    q_ep_all: torch.Tensor,
    K_ep_gpu: torch.Tensor,
    V_ep_gpu: torch.Tensor,
    n_full: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-head GPU episodic output over ALL T tokens + exact final log_surv (H, M) on CPU.

    Peak extra VRAM at 64K (M=8192) is ~0.55 GiB because heads are processed one at a time.
    """
    _, H, T, Dh = q_ep_all.shape
    M = K_ep_gpu.shape[2]
    ec, ks = blk.ep_chunk, blk.ep_k_slots
    n_q_chunks = (T + ec - 1) // ec
    T_qpad = n_q_chunks * ec
    pad = T_qpad - T

    alpha_ow, ow_temp, ow_thresh = blk._ow_params()
    alpha_f = float(alpha_ow.item())
    temp_f = float(ow_temp.item())
    thresh_f = float(ow_thresh.item())
    ep_scale_vec = (F.softplus(blk.raw_ep_scale) + 4.0).float()
    null_vec = blk.null_logit.float()

    o_ep_all = torch.zeros(1, H, T, Dh, device=q_ep_all.device, dtype=torch.float32)
    final_ls = torch.zeros(H, M, dtype=torch.float32)
    block_chunks = 64

    for h in range(H):
        Kf = K_ep_gpu[0, h].float()   # (M, Dh)
        Vf = V_ep_gpu[0, h].float()   # (M, Dh)
        if alpha_f > 0.0:
            sim = torch.matmul(Kf, Kf.T)  # (M, M)
            ow = alpha_f * torch.sigmoid(temp_f * (sim - thresh_f))
            del sim
            ow.triu_(diagonal=1)
            log_step = torch.log((1.0 - ow).clamp_min_(1e-6))
            del ow
            if ks > 1:
                log_by_chunk = log_step.view(M, n_full, ks).sum(dim=-1)
                del log_step
            else:
                log_by_chunk = log_step
            ls_cum = torch.cumsum(log_by_chunk, dim=-1)  # (M, n_full)
            del log_by_chunk
        else:
            ls_cum = torch.zeros(M, n_full, device=Kf.device, dtype=torch.float32)

        final_ls[h] = ls_cum[:, -1].cpu()

        qh = q_ep_all[0, h].float()
        qh_pad = F.pad(qh, (0, 0, 0, pad)) if pad > 0 else qh
        qh_c = qh_pad.view(n_q_chunks, ec, Dh)
        es_h = float(ep_scale_vec[h].item())
        nl_h = float(null_vec[h].item())

        oh_c = torch.zeros(n_q_chunks, ec, Dh, device=Kf.device, dtype=torch.float32)
        for c0 in range(1, n_q_chunks, block_chunks):
            c1 = min(c0 + block_chunks, n_q_chunks)
            nc = c1 - c0
            c_lasts = torch.arange(c0, c1, device=Kf.device).sub(1).clamp_max(n_full - 1)
            n_vis_vec = (c_lasts + 1) * ks
            n_vis_hi = int(n_vis_vec[-1].item())
            q_blk = qh_c[c0:c1].reshape(nc * ec, Dh)
            dots_blk = (es_h * torch.matmul(q_blk, Kf[:n_vis_hi].T)).view(nc, ec, n_vis_hi)
            vis_mask = torch.arange(n_vis_hi, device=Kf.device).unsqueeze(0) < n_vis_vec.unsqueeze(1)
            ls_blk = ls_cum[:n_vis_hi, c_lasts].transpose(0, 1)  # (nc, n_vis_hi)
            logits = (dots_blk + ls_blk.unsqueeze(1)).masked_fill(~vis_mask.unsqueeze(1), float("-inf"))
            nl_col = torch.full((nc, ec, 1), nl_h, device=Kf.device, dtype=torch.float32)
            w = torch.softmax(torch.cat([logits, nl_col], dim=-1), dim=-1)[..., :-1]
            oh_c[c0:c1] = torch.matmul(w, Vf[:n_vis_hi])
            del dots_blk, logits, w
        o_ep_all[0, h] = oh_c.reshape(T_qpad, Dh)[:T]
        del ls_cum, oh_c

    return o_ep_all, final_ls


@torch.no_grad()
def _eval_needle_stream_fast(
    model: EpisodicDeltaNet,
    seq_len_approx: int,
    n_u: int,
    n_ow: int,
    n_q: int,
    seed: int,
    margin_logits: float = 16.0,
) -> dict:
    """Exact GPU Layer-0 -> Layer-1 forward + CPU comparison of flat BF, MinMax, and SphericalCap."""
    n_keys, n_vals = 128, 32
    rng = torch.Generator().manual_seed(seed)
    filler_pw = max(2, seq_len_approx // (n_u + n_ow) - 2)
    xs, qp, tgt, ow = sample_sparse_needle_mqar_batch(1, n_u, n_ow, n_q, filler_pw, n_keys, n_vals, rng)
    T = xs.shape[1]
    q_positions = qp[0].tolist()
    targets = tgt[0].tolist()
    is_ow = ow[0].tolist()

    model_gpu = model.to(DEVICE).eval()
    h = model_gpu.tok_emb(xs.to(DEVICE))
    D, H, Dh = model_gpu.d_model, model_gpu.n_heads, model_gpu.Dh
    layer_records = []
    ep_scales_all, null_logits_all = [], []

    for blk in model_gpu.blocks:
        hn = blk.n1(h)
        ht = hn
        for tau in range(1, blk.conv_k):
            ht = ht + blk.conv_taps[tau - 1].view(1, 1, D) * F.pad(hn[:, :-tau], (0, 0, tau, 0), value=0.0)
        beta = torch.sigmoid(blk.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(blk.eta_head(ht))).transpose(1, 2).clamp(0.01, 2.0)
        q_raw, k_raw, v_raw = F.linear(ht, blk.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q_raw.view(1, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        kh = F.normalize(k_raw.view(1, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v_raw.view(1, T, H, Dh).transpose(1, 2)
        P_log, chi_all, U_all = triton_wy_build_state(kh, vh, beta, eta, chunk_size=blk.chunk_size)
        o_work = triton_wy_readout(qh, kh, P_log, chi_all, U_all, chunk_size=blk.chunk_size)
        u_tok = extract_u_tokens(U_all, T)

        ec, ks = blk.ep_chunk, blk.ep_k_slots
        n_full = T // ec
        T_full = n_full * ec
        surp = u_tok[:, :, :T_full].float().norm(dim=-1).mean(dim=1)
        _, top_idx = torch.topk(surp.view(1, n_full, ec), k=ks, dim=-1, sorted=False)
        top_idx, _ = torch.sort(top_idx, dim=-1)
        abs_idx = (top_idx + (torch.arange(n_full, device=DEVICE) * ec).view(1, n_full, 1)).reshape(1, n_full * ks)
        M = n_full * ks

        k_ep_all = F.normalize(F.linear(k_raw, blk.w_ep_k).view(1, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        q_ep_all = F.normalize(F.linear(q_raw, blk.w_ep_q).view(1, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        g_idx = abs_idx.unsqueeze(1).unsqueeze(-1).expand(1, H, M, Dh)
        K_ep_gpu = torch.gather(k_ep_all, dim=2, index=g_idx)
        V_ep_gpu = torch.gather(vh, dim=2, index=g_idx)

        # 100% exact Layer-0 -> Layer-1 GPU forward + exact final_ls
        o_ep_gpu, final_ls = _exact_episodic_gpu_and_final_ls(blk, q_ep_all, K_ep_gpu, V_ep_gpu, n_full)

        K_ep = K_ep_gpu[0].float().cpu()
        V_ep = V_ep_gpu[0].float().cpu()
        q_ep_q = q_ep_all[0, :, q_positions].transpose(0, 1).float().cpu()  # (n_q, H, Dh)

        alpha_ow, ow_temp, ow_thresh = blk._ow_params()
        a_f, t_f, th_f = float(alpha_ow.item()), float(ow_temp.item()), float(ow_thresh.item())
        es = (F.softplus(blk.raw_ep_scale) + 4.0).float().cpu()
        nl = blk.null_logit.float().cpu()
        ep_g = float(torch.sigmoid(blk.raw_ep_gate).item())
        ep_scales_all.append(float(es.mean().item()))
        null_logits_all.append(float(nl.mean().item()))

        # Build MinMax from exact final_ls; at 16K verify real online write-pruning, at 64K use exact slot_ls
        mm = _build_minmax_from_flat(K_ep, V_ep, final_ls, block_size=16)
        sc = SphericalCapIndex(H, Dh, Dh, max_cap_size=16, split_cos_thresh=0.55 if Dh >= 16 else 0.70)
        if M <= 2500:
            for si in range(M):
                sc.append_slot(K_ep[:, si], V_ep[:, si], a_f, t_f, th_f, prune_writes=True)
        else:
            for si in range(M):
                sc.append_slot(K_ep[:, si], V_ep[:, si], 0.0, t_f, th_f, prune_writes=False, slot_ls=final_ls[:, si])

        # Untimed UB audit
        sc_viol = _count_ub_violations(sc, [q_ep_q[qi] for qi in range(n_q)], n_check=16)

        # 1. Flat vectorized brute-force timing (1 warmup)
        _ = flat_bruteforce(K_ep, V_ep, final_ls, q_ep_q[0], es, nl)
        t0 = time.perf_counter()
        o_bf = [flat_bruteforce(K_ep, V_ep, final_ls, q_ep_q[qi], es, nl) for qi in range(n_q)]
        bf_ms = 1000.0 * (time.perf_counter() - t0) / n_q

        # 2. MinMax timing (1 warmup)
        _ = mm.query_pruned(q_ep_q[0], es, nl, margin_logits=margin_logits)
        mm_ev, mm_tot, o_mm = 0, 0, []
        t0 = time.perf_counter()
        for qi in range(n_q):
            om, e1, t1 = mm.query_pruned(q_ep_q[qi], es, nl, margin_logits=margin_logits)
            mm_ev += e1
            mm_tot += t1
            o_mm.append(om)
        mm_ms = 1000.0 * (time.perf_counter() - t0) / n_q
        mm_err = max(float((om - ref).abs().max().item()) for om, ref in zip(o_mm, o_bf))

        # 3. SphericalCap timing (1 warmup)
        _ = sc.query_pruned(q_ep_q[0], es, nl, margin_logits=margin_logits)
        sc_ev, sc_tot, sc_slots_eval, o_sc = 0, 0, 0, []
        t0 = time.perf_counter()
        for qi in range(n_q):
            os_, e1, t1 = sc.query_pruned(q_ep_q[qi], es, nl, margin_logits=margin_logits)
            sc_ev += e1
            sc_tot += t1
            sc_slots_eval += sc.last_slots_eval
            o_sc.append(os_)
        sc_ms = 1000.0 * (time.perf_counter() - t0) / n_q
        sc_err = max(float((os_ - ref).abs().max().item()) for os_, ref in zip(o_sc, o_bf))

        mean_caps = sum(sc.n_caps) / H
        mean_tot_caps = sc_tot / n_q
        mean_tot_slots_eval = sc_slots_eval / n_q

        layer_records.append({
            "slots": M,
            "bf_ms": bf_ms,
            "mm_ms": mm_ms,
            "sc_ms": sc_ms,
            "mm_pruned_pct": 100.0 * (1.0 - mm_ev / max(mm_tot, 1)),
            "mm_err": mm_err,
            "sc_pruned_pct": 100.0 * (1.0 - sc_ev / max(sc_tot, 1)),
            "sc_err": sc_err,
            "sc_viol": sc_viol,
            "sc_cap_fill": M / max(mean_caps, 1e-6),
            "sc_dot_red_x": (H * M) / max(mean_tot_caps + mean_tot_slots_eval, 1e-6),
        })

        # Advance layer h with exact o_ep_gpu across ALL T tokens
        o_comb = (o_work + ep_g * o_ep_gpu.to(o_work.dtype)).transpose(1, 2).reshape(1, T, D)
        hop = F.linear(o_comb, blk.w_o) + F.linear(F.pad(hn[:, :-1], (0, 0, 1, 0), value=0.0), blk.w_lag1)
        h = h + hop
        u = blk.n2(h)
        g, val = F.linear(u, blk.w_gv).chunk(2, dim=-1)
        h = h + F.linear(F.silu(g + blk.ff_bias.view(1, 1, -1)) * val, blk.w_ff_o)

    lg_q = model_gpu.readout_from_flat(model_gpu.norm(h))[0, q_positions].argmax(-1).cpu().tolist()
    hits = [pred == tg for pred, tg in zip(lg_q, targets)]
    ow_hits = [ok for ok, flag in zip(hits, is_ow) if flag]

    bf_ms_sum = sum(r["bf_ms"] for r in layer_records)
    mm_ms_sum = sum(r["mm_ms"] for r in layer_records)
    sc_ms_sum = sum(r["sc_ms"] for r in layer_records)
    return {
        "seq_len": T,
        "slots_per_layer": layer_records[0]["slots"],
        "learned_ep_scale_mean": round(sum(ep_scales_all) / len(ep_scales_all), 3),
        "learned_null_logit_mean": round(sum(null_logits_all) / len(null_logits_all), 3),
        "acc": round(100.0 * sum(hits) / len(hits), 2),
        "ow_acc": round(100.0 * sum(ow_hits) / max(len(ow_hits), 1), 2),
        "bf_ms_per_q": round(bf_ms_sum, 3),
        "minmax_pruned_pct": round(sum(r["mm_pruned_pct"] for r in layer_records) / len(layer_records), 2),
        "minmax_ms_per_q": round(mm_ms_sum, 3),
        "minmax_parity_err": float(f"{max(r['mm_err'] for r in layer_records):.2e}"),
        "sph_pruned_pct": round(sum(r["sc_pruned_pct"] for r in layer_records) / len(layer_records), 2),
        "sph_ms_per_q": round(sc_ms_sum, 3),
        "sph_speedup_vs_bf": round(bf_ms_sum / max(sc_ms_sum, 1e-6), 2),
        "sph_true_dot_reduction_x": round(sum(r["sc_dot_red_x"] for r in layer_records) / len(layer_records), 2),
        "sph_mean_cap_fill": round(sum(r["sc_cap_fill"] for r in layer_records) / len(layer_records), 2),
        "sph_parity_err": float(f"{max(r['sc_err'] for r in layer_records):.2e}"),
        "sph_ub_violations": sum(r["sc_viol"] for r in layer_records),
    }


def main():
    t_start = time.perf_counter()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print("\n=== Pillar 8B.1: Synthetic Dimensionality & Scale Stress (CPU, flat BF baseline) ===", flush=True)
    synth = []
    for dk in (8, 32, 48, 64):
        for n_slots in (2048, 8192):
            for mode in ("tight_clustered", "clustered", "isotropic"):
                row = _bench_index_synth(dk, n_slots, mode)
                synth.append(row)
                print(
                    f"  Dk={dk:2d} M={n_slots:4d} {mode:15s} | BF={row['bf_ms']:.3f}ms | MM={row['minmax_pruned_pct']:5.1f}% ({row['minmax_ms']:.2f}ms) | "
                    f"Sph={row['sph_pruned_pct']:5.1f}% ({row['sph_ms']:.3f}ms, {row['sph_speedup_vs_bf']:.2f}x, dotRed={row['sph_true_dot_reduction_x']:.2f}x, fill={row['sph_mean_cap_fill']:.1f}) | "
                    f"err={row['sph_parity_err']:.1e} viol={row['sph_ub_violations']}",
                    flush=True,
                )

    print("\n=== Pillar 8B.2: Live 16K & 64K Needle Recall (Trained Delta-Episodic WY-12.5%) ===", flush=True)
    specs = (
        (64, 8, 128_000, None, None, "Dh8_default"),
        (128, 4, 160_000, None, None, "Dh32_default"),
        (128, 4, 160_000, 24.0, 12.0, "Dh32_sharp"),
    )
    live = {}
    for d_model, n_heads, target_p, init_es, init_nl, label in specs:
        mdl, np_ = _train_sparse_ep_model(
            d_model, n_heads, target_p=target_p,
            init_raw_ep_scale=init_es, init_null_logit=init_nl, label=label,
        )
        r16 = _eval_needle_stream_fast(mdl, 16384, 50, 15, 50, seed=16384)
        print(
            f"  [{label}] 16K (s={r16['learned_ep_scale_mean']:.1f}, nl={r16['learned_null_logit_mean']:.1f}): "
            f"acc={r16['acc']:.1f}% ow={r16['ow_acc']:.1f}% | BF={r16['bf_ms_per_q']:.3f}ms | MM={r16['minmax_pruned_pct']:.1f}% | "
            f"Sph={r16['sph_pruned_pct']:.1f}% ({r16['sph_ms_per_q']:.3f}ms, {r16['sph_speedup_vs_bf']:.2f}x, dotRed={r16['sph_true_dot_reduction_x']:.2f}x, fill={r16['sph_mean_cap_fill']:.1f}) err={r16['sph_parity_err']:.1e} viol={r16['sph_ub_violations']}",
            flush=True,
        )
        r64 = _eval_needle_stream_fast(mdl, 65536, 100, 30, 100, seed=65536)
        live[label] = {"params": np_, "16k_needles": r16, "64k_needles": r64}
        print(
            f"  [{label}] 64K (s={r64['learned_ep_scale_mean']:.1f}, nl={r64['learned_null_logit_mean']:.1f}): "
            f"acc={r64['acc']:.1f}% ow={r64['ow_acc']:.1f}% | BF={r64['bf_ms_per_q']:.3f}ms | MM={r64['minmax_pruned_pct']:.1f}% | "
            f"Sph={r64['sph_pruned_pct']:.1f}% ({r64['sph_ms_per_q']:.3f}ms, {r64['sph_speedup_vs_bf']:.2f}x, dotRed={r64['sph_true_dot_reduction_x']:.2f}x, fill={r64['sph_mean_cap_fill']:.1f}) err={r64['sph_parity_err']:.1e} viol={r64['sph_ub_violations']}",
            flush=True,
        )
        del mdl
        torch.cuda.empty_cache()

    best_key = max(live.keys(), key=lambda k: live[k]["64k_needles"]["sph_pruned_pct"])
    best_l = live[best_key]
    all_viol = sum(r["sph_ub_violations"] for r in synth) + sum(
        v["16k_needles"]["sph_ub_violations"] + v["64k_needles"]["sph_ub_violations"] for v in live.values()
    )
    max_err = max(
        [r["sph_parity_err"] for r in synth]
        + [v["16k_needles"]["sph_parity_err"] for v in live.values()]
        + [v["64k_needles"]["sph_parity_err"] for v in live.values()]
    )
    gates = {
        "best_model_64k_prune": best_key,
        "zero_ub_violations": all_viol == 0,
        "lossless_parity_lt_1e5": max_err < 1e-5,
        "pruned_16k_ge_80": best_l["16k_needles"]["sph_pruned_pct"] >= 80.0,
        "pruned_64k_ge_80": best_l["64k_needles"]["sph_pruned_pct"] >= 80.0,
        "speedup_ge_4x": (best_l["16k_needles"]["sph_speedup_vs_bf"] >= 4.0) or (best_l["64k_needles"]["sph_speedup_vs_bf"] >= 4.0),
        "recall_16k_ge_80": best_l["16k_needles"]["acc"] >= 80.0,
        "recall_64k_ge_80": best_l["64k_needles"]["acc"] >= 80.0,
    }
    out = {
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "part8b1_synth_stress": synth,
        "part8b2_live_needles": live,
        "kill_gates": gates,
    }
    Path(ROOT / "results" / "results_v15_pillar8b_spherical.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results/results_v15_pillar8b_spherical.json ({out['elapsed_s']}s) | GATES={gates}", flush=True)


if __name__ == "__main__":
    main()
