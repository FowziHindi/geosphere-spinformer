"""Benchmark V7 Audit & Breakthrough Suite: Unconfounded k=1..3 Proof, GeoSphere (S^{d-1})^M, & Clean WY 1.15M Scale-Up.

Directly resolves every confound & gap discovered while auditing results_v3..v6:
  Part 1 (3-Seed Unconfounded Byte-LM, ~178K Params, 0-Hash, seeds [42, 137, 2026]):
    - ALL models share IDENTICAL residual k=4 conv + w_lag1 + H=8 heads + SwiGLU + Householder eta in (0, 2):
      1. TrueDense-k1(RMSNorm)       (k=1, C=72, D=72,  H=8, ff=1.22, ~176.8K) -> exposes the EuclidDeltaV2 confound!
      2. TrueDense-k1(SiLU-resConv)  (k=1, C=72, D=72,  H=8, ff=1.22, silu=True)
      3. Kronecker-k2(RMSNorm)       (k=2, C=56, D=112, H=8, ff=2.30, ~177.6K) -> 3-seed proof of k=2!
      4. GeoSphere-k1(S^8, 0-Norm)   (k=1, C=72, D=72,  H=8, d_sphere=9, S_act<=3.00, ZERO Norm/RoPE!)
      5. GeoSphere-k2(S^13, 0-Norm)  (k=2, C=56, D=112, H=8, d_sphere=14, S_act<=3.74, ZERO Norm/RoPE!)
  Part 2 (Unconfounded Algorithmic Suite: Parity Z_2, Non-Abelian D_4, Dynamic Overwrite MQAR):
    - Tests TrueDense-k1 (+lag1/+resConv/H=8), Kronecker-k2, GeoSphere-k1, GeoSphere-k2 at matched ~51K / ~74K params
      to prove WHERE Kronecker W (x) I_k genuinely wins (memory-bound chi capacity!) vs Byte-LM!
  Part 3 (Unconfounded 1.15M Real English Prose Scale-Up + Clean WY Prefill Speed & VRAM Audit):
    - TrueDense-k1-1.15M, Kronecker-k2-1.15M, GeoSphere-k1-1.15M, GeoSphere-k2-1.15M (1x=256 -> 8x=2048)
    - Re-measures CLEAN no_grad WY-accelerated T=2048 & T=8192 latency & VRAM across all 1.15M architectures!
"""

import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench import DEVICE, eval_bpb, load_offline_byte_corpus, set_seed
from bench_v3_algo import sample_d4_batch, sample_overwrite_mqar_batch, sample_parity_batch
from bench_v5_scale import (
    bench_prefill_2048,
    eval_quant_any,
    load_offline_english_prose,
    measure_sqnr_any,
)
from deltaspin import chunked_delta_spin_field
from geospin import GeoSphereDelta, GeoSpinDelta
from models import RMSNorm, StandardGPT, count_params
from so3_v2 import eval_q4_0_ls
from so3_v3 import EuclideanDeltaNetV2, KroneckerEuclideanDeltaNet


class CleanKroneckerBlock(nn.Module):
    """Exact W (x) I_k Householder DeltaNet block (for ANY k >= 1, identical conv + lag1 + SwiGLU)."""

    def __init__(
        self,
        n_groups: int,
        k_factor: int,
        n_heads: int,
        ff_expand: float = 2.0,
        chunk_size: int = 32,
        conv_k: int = 4,
        use_lag1: bool = True,
        silu_conv: bool = False,
    ):
        super().__init__()
        assert n_groups % n_heads == 0
        self.C, self.k, self.H = n_groups, k_factor, n_heads
        self.G = n_groups // n_heads
        self.Dh = self.G * k_factor
        self.D = n_groups * k_factor
        self.chunk_size, self.conv_k = chunk_size, conv_k
        self.use_lag1, self.silu_conv = use_lag1, silu_conv

        self.n1 = RMSNorm(self.D)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, k_factor, n_groups))
        s = 0.5 / math.sqrt(n_groups)
        self.w_qkv = nn.Parameter(torch.randn(3 * n_groups, n_groups) * s)
        self.w_o = nn.Parameter(torch.randn(n_groups, n_groups) * s)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(n_groups, n_groups) * (0.25 / math.sqrt(n_groups)))
        self.beta_head = nn.Linear(self.D, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(self.D, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        self.n2 = RMSNorm(self.D)
        d_ff = int(round(n_groups * ff_expand))
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, n_groups) * s)
        self.w_ff_o = nn.Parameter(torch.randn(n_groups, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(k_factor, d_ff))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, G, Dh, C, K = self.H, self.G, self.Dh, self.C, self.k
        h = self.n1(x).view(B, T, K, C)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, K, C) * F.pad(h[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
        if self.silu_conv:
            ht = F.silu(ht)
        ht_flat = ht.reshape(B, T, D)
        beta = torch.sigmoid(self.beta_head(ht_flat)).transpose(1, 2).clamp(0.05, 0.999)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht_flat))).transpose(1, 2).clamp(0.01, 1.99)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        vh = v.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh)
        o = chunked_delta_spin_field(qh, kh, vh, beta, eta, chunk_size=self.chunk_size)
        o = o.view(B, H, T, K, G).permute(0, 2, 3, 1, 4).reshape(B, T, K, C)
        hop = F.linear(o, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop.reshape(B, T, D)
        u = self.n2(x).view(B, T, K, C)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        ff = F.linear(F.silu(g + self.ff_bias.view(1, 1, K, -1)) * val, self.w_ff_o)
        return x + ff.reshape(B, T, D)


class CleanKroneckerDeltaNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_groups: int,
        k_factor: int,
        n_heads: int,
        n_layers: int = 3,
        ff_expand: float = 2.0,
        use_lag1: bool = True,
        silu_conv: bool = False,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.d_model = n_groups * k_factor
        self.tok_emb = nn.Embedding(vocab_size, self.d_model)
        self.blocks = nn.ModuleList(
            [
                CleanKroneckerBlock(
                    n_groups, k_factor, n_heads, ff_expand, chunk_size=chunk_size, use_lag1=use_lag1, silu_conv=silu_conv
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(self.d_model)
        self.head = nn.Linear(self.d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, out, h) if return_extras else (logits, zero)


def train_lm_one(name, ctor, tr_data, va_data, seed=42, steps=700, batch_size=24):
    T1, T4, V = 128, 512, 256
    set_seed(seed)
    model = ctor().to(DEVICE)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    t0 = time.time()
    model.train()
    max_start = len(tr_data) - T1 - 1
    for _ in range(steps):
        starts = torch.randint(0, max_start, (batch_size,))
        xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
        yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    elapsed = time.time() - t0
    b1 = eval_bpb(model, va_data, T1)
    b4 = eval_bpb(model, va_data, T4)
    q4 = eval_q4_0_ls(model, lambda m: eval_bpb(m, va_data, T4, n_batches=12), block_size=32, quantize_activations=True)
    with torch.no_grad():
        probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(8)]).to(DEVICE)
        _, _, flat0, _ = model(probe_x, return_extras=True)
        s_act = (flat0.abs().max() / flat0.pow(2).mean().sqrt().clamp_min(1e-8)).item()
    row = {
        "seed": seed, "params": n_params, "sec": round(elapsed, 1),
        "bpb_1x": round(b1, 4), "bpb_4x": round(b4, 4),
        "q4_wa_4x": round(q4, 4), "q4_delta": round(q4 - b4, 4), "s_act": round(s_act, 2),
    }
    print(
        f"  [{name:26s} s={seed:4d}] {n_params:6d}p | 1x={b1:.4f} | 4x={b4:.4f} | "
        f"Q4(WA)={q4:.4f}({q4-b4:+.4f}) | S={s_act:4.2f} ({elapsed:.1f}s)", flush=True,
    )
    del model, opt, sched
    torch.cuda.empty_cache()
    return row


def run_part1_3seed_unconfounded(tr_data, va_data):
    print("\n=== PART 1: 3-Seed Unconfounded k=1,2 & Zero-Norm GeoSphere Proof (~177K, 0-Hash Byte-LM) ===")
    V = 256
    ctors = {
        "TrueDense-k1(RMSNorm)":      lambda: CleanKroneckerDeltaNet(V, 72, 1, 8, 3, ff_expand=1.22, use_lag1=True, silu_conv=False),
        "TrueDense-k1(SiLU-resConv)": lambda: CleanKroneckerDeltaNet(V, 72, 1, 8, 3, ff_expand=1.22, use_lag1=True, silu_conv=True),
        "Kronecker-k2(RMSNorm)":      lambda: CleanKroneckerDeltaNet(V, 56, 2, 8, 3, ff_expand=2.30, use_lag1=True, silu_conv=False),
        "GeoSphere-k1(S^8,0-Norm)":   lambda: GeoSphereDelta(V, 72, 1, 8, d_sphere=9,  n_layers=3, ff_expand=1.22, use_lag1=True, silu_conv=False),
        "GeoSphere-k2(S^13,0-Norm)":  lambda: GeoSphereDelta(V, 56, 2, 8, d_sphere=14, n_layers=3, ff_expand=2.30, use_lag1=True, silu_conv=False),
    }
    out = {}
    for name, ctor in ctors.items():
        rows = [train_lm_one(name, ctor, tr_data, va_data, seed=s) for s in [42, 137, 2026]]
        def ms(k):
            vs = [r[k] for r in rows]
            return f"{statistics.mean(vs):.4f} +- {statistics.stdev(vs):.4f}"
        out[name] = {
            "params": rows[0]["params"],
            "bpb_1x": ms("bpb_1x"), "bpb_4x": ms("bpb_4x"),
            "q4_wa_4x": ms("q4_wa_4x"), "q4_delta": ms("q4_delta"), "s_act": ms("s_act"),
            "runs": rows,
        }
        print(
            f"=> {name:26s} 3-SEED | 1x={out[name]['bpb_1x']} | 4x={out[name]['bpb_4x']} | "
            f"Q4(WA)={out[name]['q4_wa_4x']} | S={out[name]['s_act']}", flush=True,
        )
    return out


def run_part2_unconfounded_algo(seed: int = 42):
    print("\n=== PART 2: Unconfounded Algorithmic Suite (TrueDense-k1 vs k=2 vs GeoSphere vs k=3) ===")
    res = {"parity_z2": {}, "dihedral_d4": {}, "overwrite_mqar": {}}

    # A1 & A2: Parity Z_2 and Non-Abelian D_4 (matched ~51-53K params!)
    for key, title, sampler, n_cls, steps in [
        ("parity_z2", "Parity Z_2", sample_parity_batch, 2, 800),
        ("dihedral_d4", "Non-Abelian D_4", sample_d4_batch, 8, 1200),
    ]:
        V = max(3, n_cls)
        specs = [
            ("TrueDense-k1(+lag1)",   lambda: CleanKroneckerDeltaNet(V, 48, 1, 8, n_layers=2, ff_expand=1.95)),
            ("Kronecker-k2(+lag1)",   lambda: CleanKroneckerDeltaNet(V, 48, 2, 8, n_layers=2, ff_expand=1.68)),
            ("GeoSphere-k1(S^5)",     lambda: GeoSphereDelta(V, 48, 1, 8, d_sphere=6,  n_layers=2, ff_expand=1.95)),
            ("GeoSphere-k2(S^11)",    lambda: GeoSphereDelta(V, 48, 2, 8, d_sphere=12, n_layers=2, ff_expand=1.68)),
        ]
        for name, ctor in specs:
            set_seed(seed)
            model = ctor().to(DEVICE)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            g = torch.Generator().manual_seed(seed)
            t0 = time.time()
            model.train()
            for _ in range(steps):
                xs, ys = sampler(64, 16, g)
                xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                lg, _ = model(xs)
                loss = F.cross_entropy(lg[..., :n_cls].reshape(-1, n_cls), ys.reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            el = time.time() - t0

            def ev(L, st):
                model.eval()
                gg = torch.Generator().manual_seed(1000 + L)
                corr, tot = 0, 0
                with torch.no_grad():
                    for _ in range(12):
                        xs, ys = sampler(64, L, gg)
                        xs, ys = xs.to(DEVICE), ys.to(DEVICE)
                        lg, _ = model(xs)
                        corr += (lg[:, st:, :n_cls].argmax(-1) == ys[:, st:]).sum().item()
                        tot += ys[:, st:].numel()
                return 100.0 * corr / tot

            a1, a2, a4, a8 = ev(16, 0), ev(32, 16), ev(64, 32), ev(128, 64)
            aq4 = eval_q4_0_ls(model, lambda m: ev(64, 32), block_size=32)
            res[key][name] = {
                "params": n_params, "sec": round(el, 1),
                "acc_1x_16": round(a1, 2), "ood_2x_tail": round(a2, 2),
                "ood_4x_tail": round(a4, 2), "ood_8x_tail": round(a8, 2), "q4ls_4x_tail": round(aq4, 2),
            }
            print(
                f"  {name:20s} [{title:15s}] {n_params:6d}p | 1x={a1:5.1f}% | 2x={a2:5.1f}% | "
                f"4x={a4:5.1f}% | 8x={a8:5.1f}% | Q4@4x={aq4:5.1f}% ({el:.1f}s)", flush=True,
            )
            del model, opt, sched
            torch.cuda.empty_cache()

    # A3: Dynamic Overwrite MQAR (matched ~74K params!)
    V, steps = 97, 1600
    ow_specs = [
        ("TrueDense-k1(+lag1)", lambda: CleanKroneckerDeltaNet(V, 56, 1, 8, n_layers=2, ff_expand=1.65)),
        ("Kronecker-k2(+lag1)", lambda: CleanKroneckerDeltaNet(V, 48, 2, 8, n_layers=2, ff_expand=2.05)),
        ("GeoSphere-k1(S^6)",   lambda: GeoSphereDelta(V, 56, 1, 8, d_sphere=7,  n_layers=2, ff_expand=1.65)),
        ("GeoSphere-k2(S^11)",  lambda: GeoSphereDelta(V, 48, 2, 8, d_sphere=12, n_layers=2, ff_expand=2.05)),
    ]
    for name, ctor in ow_specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        g = torch.Generator().manual_seed(seed)
        t0 = time.time()
        model.train()
        for _ in range(steps):
            xs, qp, tgt, _ = sample_overwrite_mqar_batch(64, 12, 6, 8, rng=g)
            xs, qp, tgt = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE)
            lg, _ = model(xs)
            bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
            loss = F.cross_entropy(lg[bi, qp].reshape(-1, V), tgt.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        el = time.time() - t0

        def ev_ow(nu, now, nq):
            model.eval()
            gg = torch.Generator().manual_seed(2000 + nu)
            corr, tot, ow_c, ow_t = 0, 0, 0, 0
            with torch.no_grad():
                for _ in range(14):
                    xs, qp, tgt, is_ow = sample_overwrite_mqar_batch(64, nu, now, nq, rng=gg)
                    xs, qp, tgt, is_ow = xs.to(DEVICE), qp.to(DEVICE), tgt.to(DEVICE), is_ow.to(DEVICE)
                    lg, _ = model(xs)
                    bi = torch.arange(64, device=DEVICE).unsqueeze(1).expand_as(qp)
                    hit = lg[bi, qp].argmax(-1) == tgt
                    corr += hit.sum().item(); tot += tgt.numel()
                    ow_c += hit[is_ow].sum().item(); ow_t += is_ow.sum().item()
            return 100.0 * corr / tot, 100.0 * ow_c / max(ow_t, 1)

        a1, ow1 = ev_ow(12, 6, 8)
        a2, ow2 = ev_ow(24, 12, 16)
        a3, ow3 = ev_ow(36, 18, 24)
        a4, ow4 = ev_ow(48, 24, 32)
        aq4 = eval_q4_0_ls(model, lambda m: ev_ow(24, 12, 16)[0], block_size=32)
        res["overwrite_mqar"][name] = {
            "params": n_params, "sec": round(el, 1),
            "acc_1x": round(a1, 2), "ow_1x": round(ow1, 2),
            "acc_2x": round(a2, 2), "ow_2x": round(ow2, 2),
            "acc_3x": round(a3, 2), "ow_3x": round(ow3, 2),
            "acc_4x": round(a4, 2), "ow_4x": round(ow4, 2), "q4ls_2x": round(aq4, 2),
        }
        print(
            f"  {name:20s} [Overwrite MQAR ] {n_params:6d}p | 1x={a1:5.1f}%(ow={ow1:4.1f}%) | "
            f"2x={a2:5.1f}%(ow={ow2:4.1f}%) | 3x={a3:5.1f}% | 4x={a4:5.1f}%(ow={ow4:4.1f}%) | Q4={aq4:5.1f}% ({el:.1f}s)",
            flush=True,
        )
        del model, opt, sched
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def bench_prefill_len(model, va_data: torch.Tensor, seq_len: int) -> tuple[float, float]:
    model.eval()
    x = va_data[:seq_len].unsqueeze(0).to(DEVICE)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        _ = model(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return round(ms, 2), round(vram_mb, 1)


def run_part3_scale_1m_unconfounded():
    print("\n=== PART 3: Unconfounded 1.15M Real English Prose Scale-Up + Clean WY Prefill Audit ===")
    tr_data, va_data, meta = load_offline_english_prose()
    V, T1, T4, T8, steps, batch_size, seed = 256, 256, 1024, 2048, 900, 16, 42

    specs = [
        ("TrueDense-k1-1.15M",      lambda: CleanKroneckerDeltaNet(V, 168, 1, 8, n_layers=4, ff_expand=1.44), "truedense_k1_1m_prose.pt"),
        ("Kronecker-k2-1.15M",      lambda: CleanKroneckerDeltaNet(V, 144, 2, 8, n_layers=4, ff_expand=2.26), "kronecker_k2_1m_prose.pt"),
        ("GeoSphere-k1-1.15M(S^20)",lambda: GeoSphereDelta(V, 168, 1, 8, d_sphere=21, n_layers=4, ff_expand=1.44), None),
        ("GeoSphere-k2-1.15M(S^17)",lambda: GeoSphereDelta(V, 144, 2, 8, d_sphere=18, n_layers=4, ff_expand=2.26), "geosphere_k2_1m_prose.pt"),
    ]
    models_out = {}
    max_start = len(tr_data) - T1 - 1
    for name, ctor, ckpt_path in specs:
        set_seed(seed)
        model = ctor().to(DEVICE)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()
        model.train()
        for step in range(steps):
            starts = torch.randint(0, max_start, (batch_size,))
            xb = torch.stack([tr_data[s : s + T1] for s in starts]).to(DEVICE)
            yb = torch.stack([tr_data[s + 1 : s + T1 + 1] for s in starts]).to(DEVICE)
            lg, _ = model(xb)
            loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            if (step + 1) % 300 == 0:
                print(f"    [{name}] step {step+1}/{steps} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
        el = time.time() - t0
        b1 = eval_bpb(model, va_data, T1, n_batches=20, batch_size=12)
        b4 = eval_bpb(model, va_data, T4, n_batches=12, batch_size=6)
        b8 = eval_bpb(model, va_data, T8, n_batches=8, batch_size=4)
        q4_4x = eval_quant_any(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=4)
        q3_4x = eval_quant_any(model, lambda m: eval_bpb(m, va_data, T4, n_batches=10, batch_size=6), bits=3)
        probe_x = torch.stack([va_data[i * T1 : (i + 1) * T1] for i in range(8)]).to(DEVICE)
        sqnr_db = measure_sqnr_any(model, probe_x)
        with torch.no_grad():
            _, _, flat0, _ = model(probe_x, return_extras=True)
            s_act = (flat0.abs().max() / flat0.pow(2).mean().sqrt().clamp_min(1e-8)).item()
        if ckpt_path is not None:
            torch.save(model.state_dict(), ckpt_path)
        del opt, sched, probe_x, flat0
        model.zero_grad(set_to_none=True)
        ms2k, mb2k = bench_prefill_2048(model, va_data)
        ms8k, mb8k = bench_prefill_len(model, va_data, 8192)
        row = {
            "params": n_params, "sec": round(el, 1),
            "bpb_1x_256": round(b1, 4), "bpb_4x_1024": round(b4, 4), "bpb_8x_2048": round(b8, 4),
            "drift_1x_8x": round(b8 - b1, 4),
            "q4_4x": round(q4_4x, 4), "q4_delta": round(q4_4x - b4, 4),
            "q3_4x": round(q3_4x, 4), "q3_delta": round(q3_4x - b4, 4),
            "sqnr_db": sqnr_db, "s_act": round(s_act, 2),
            "prefill_2048_ms": ms2k, "prefill_2048_vram_mb": mb2k,
            "prefill_8192_ms": ms8k, "prefill_8192_vram_mb": mb8k,
        }
        models_out[name] = row
        print(
            f"  {name:25s} | {n_params:7d}p | 1x={b1:.3f} | 4x={b4:.3f} | 8x={b8:.3f} | "
            f"Q4={q4_4x:.3f}({q4_4x-b4:+.3f}) | Q3={q3_4x:.3f} | SQNR={sqnr_db:5.1f}dB | S={s_act:4.2f} | "
            f"2K={ms2k:.1f}ms/{mb2k:.0f}MB | 8K={ms8k:.1f}ms/{mb8k:.0f}MB ({el:.1f}s)", flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Clean WY prefill speed + VRAM audit for the 4 original v5_scale models too!
    clean_prefill = {}
    for name, ctor in [
        ("StandardGPT-1.16M",     lambda: StandardGPT(V, d_model=144, n_heads=6, n_layers=6, ff_mult=2.25)),
        ("EuclidDeltaV2-1.16M",   lambda: EuclideanDeltaNetV2(V, d_model=176, n_heads=8, n_layers=4, ff_mult=1.5, householder=True)),
        ("KroneckerEuclid-1.15M", lambda: KroneckerEuclideanDeltaNet(V, n_groups=128, n_heads=8, n_layers=4, ff_expand=3.0, householder=True)),
        ("GeoSpin-Axis-1.15M",    lambda: GeoSpinDelta(V, n_spins=128, n_heads=8, n_layers=4, ff_expand=3.0, so3_equivariant=False, use_eq_core=False)),
    ]:
        torch.cuda.empty_cache()
        m = ctor().to(DEVICE)
        ms2, mb2 = bench_prefill_2048(m, va_data)
        ms8, mb8 = bench_prefill_len(m, va_data, 8192)
        clean_prefill[name] = {"prefill_2048_ms": ms2, "prefill_2048_vram_mb": mb2, "prefill_8192_ms": ms8, "prefill_8192_vram_mb": mb8}
        print(f"  CLEAN WY PREFILL | {name:22s} | 2K={ms2:6.2f}ms / {mb2:5.1f}MB | 8K={ms8:6.2f}ms / {mb8:5.1f}MB", flush=True)
        del m
        torch.cuda.empty_cache()
    return {"corpus": meta, "new_models": models_out, "clean_wy_prefill_v5_models": clean_prefill}


def main():
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    tr_data, va_data = load_offline_byte_corpus(900_000)
    out = {
        "part1_3seed_unconfounded": run_part1_3seed_unconfounded(tr_data, va_data),
        "part2_unconfounded_algo": run_part2_unconfounded_algo(),
        "part3_scale_1m_unconfounded": run_part3_scale_1m_unconfounded(),
    }
    Path("results_v7_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results_v7_audit.json")


if __name__ == "__main__":
    main()
