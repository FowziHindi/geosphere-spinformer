"""Phase 7 Pillar 7A: Self-Referential Picard-DeltaNet.

Breaks the input-only transition ceiling of parallel-scan models (Mamba-2, Gated DeltaNet, GLA,
RWKV, TrueDense-k1). Instead of computing (k_t, v_t, beta_t, eta_t) blind to memory state chi_{t-1},
each token first reads memory (r_t = chi_{t-1} @ q_t) and feeds r_t through a bounded, jointly
nonlinear write controller f_theta(x_t, r_t) to decide WHAT and WHETHER to write.

Training executes in parallel across sequence length T using Chunk-Picard fixed-point iteration
over composable triton_wy_build_state + triton_wy_readout primitives via the exact causal identity:
    r_t = chi_{t-1} @ q_t = (o_t - (q_t . k_t) * u_t) / beta_t
Streaming inference is an exact 1-pass O(1)-state update with zero Picard loop.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm
from triton_wy import extract_u_tokens, triton_wy_build_state, triton_wy_readout


class PicardDeltaBlock(nn.Module):
    """TrueDense-k1 block with state-conditioned write controller trained via Chunk-Picard iteration."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 512,
        d_fb: int | None = None,
        chunk_size: int = 64,
        conv_k: int = 4,
        n_picard: int = 2,
        max_fb_gain: float = 0.5,
        init_fb_gain: float = 0.15,
        v_fb_scale: float = 1.0,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        assert 0.0 < init_fb_gain < max_fb_gain, "init_fb_gain must lie strictly in (0, max_fb_gain)"
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.d_ff = d_ff
        self.d_fb = (d_model // 2) if d_fb is None else d_fb
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.n_picard = n_picard
        self.max_fb_gain = max_fb_gain
        self.v_fb_scale = v_fb_scale
        self.use_lag1 = use_lag1

        self.n1 = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        self.w_qkv = nn.Parameter(torch.randn(3 * d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))
        else:
            self.register_parameter("w_lag1", None)

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        # Jointly nonlinear state-conditioned write controller f_theta(ht, r_t)
        self.r_norm = RMSNorm(d_model, eps=1e-4)
        sfb = 0.5 / math.sqrt(d_model)
        sfbo = 0.5 / math.sqrt(self.d_fb)
        self.w_fb_x = nn.Parameter(torch.randn(self.d_fb, d_model) * sfb)
        self.w_fb_r = nn.Parameter(torch.randn(self.d_fb, d_model) * sfb)
        self.w_fb_kv = nn.Parameter(torch.randn(2 * d_model, self.d_fb) * sfbo)
        self.w_fb_be = nn.Parameter(torch.randn(2 * n_heads, self.d_fb) * sfbo)
        ratio = init_fb_gain / max_fb_gain
        self.raw_fb_gain = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio))))

        self.n2 = RMSNorm(d_model)
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def feedback_gain(self) -> float:
        return float((self.max_fb_gain * torch.sigmoid(self.raw_fb_gain)).item())

    def _write_ctrl(
        self,
        ht: torch.Tensor,
        r_flat: torch.Tensor,
        k0: torch.Tensor,
        v0: torch.Tensor,
        beta_l0: torch.Tensor,
        eta_l0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute bounded state-conditioned (k, v, beta, eta) from (ht, pre-write readout r)."""
        # r_flat: (..., D)
        r_n = self.r_norm(r_flat)
        fb_h = F.silu(F.linear(ht, self.w_fb_x) + F.linear(r_n, self.w_fb_r))
        dk_r, dv_r = F.linear(fb_h, self.w_fb_kv).chunk(2, dim=-1)
        dbeta_r, deta_r = F.linear(fb_h, self.w_fb_be).chunk(2, dim=-1)
        g_fb = (self.max_fb_gain * torch.sigmoid(self.raw_fb_gain)).to(ht.dtype)

        k_out = k0 + g_fb * torch.tanh(dk_r)
        v_out = v0 + (g_fb * self.v_fb_scale) * torch.tanh(dv_r)
        beta_out = torch.sigmoid(beta_l0 + g_fb * torch.tanh(dbeta_r)).clamp(0.05, 1.0)
        eta_out = (2.0 * torch.sigmoid(eta_l0 + g_fb * torch.tanh(deta_r))).clamp(0.01, 2.0)
        return k_out, v_out, beta_out, eta_out

    def forward(self, x: torch.Tensor, n_picard: int | None = None) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        if T == 0:
            return x.clone()
        P_iter = self.n_picard if n_picard is None else n_picard

        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)

        q0, k0, v0 = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q0.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        beta_l0 = self.beta_head(ht)
        eta_l0 = self.eta_head(ht)

        r = torch.zeros(B, H, T, Dh, device=x.device, dtype=qh.dtype)
        o = None
        for p in range(P_iter + 1):
            r_flat = r.transpose(1, 2).reshape(B, T, D)
            k_f, v_f, beta_f, eta_f = self._write_ctrl(ht, r_flat, k0, v0, beta_l0, eta_l0)
            kh = F.normalize(k_f.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
            vh = v_f.view(B, T, H, Dh).transpose(1, 2)
            beta = beta_f.transpose(1, 2)
            eta = eta_f.transpose(1, 2)

            P_log, chi_all, U_all = triton_wy_build_state(kh, vh, beta, eta, chunk_size=self.chunk_size)
            o = triton_wy_readout(qh, kh, P_log, chi_all, U_all, chunk_size=self.chunk_size)

            if p < P_iter:
                u_tok = extract_u_tokens(U_all, T).to(o.dtype)
                qk_self = (qh * kh).sum(dim=-1, keepdim=True)
                # Exact strictly causal pre-write readout identity: r_t = chi_{t-1} @ q_t
                r_next = (o - qk_self * u_tok) / beta.to(o.dtype).unsqueeze(-1)
                # Detach earlier iterations to save VRAM; keep final Picard feedback loop differentiable
                r = r_next.detach() if p < P_iter - 1 else r_next

        o_flat = o.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o_flat, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

    @torch.no_grad()
    def step_stream(self, x_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor):
        """Exact 1-pass O(1)-state self-referential streaming update (zero Picard iteration!)."""
        B, D = x_t.shape
        H, Dh = self.H, self.Dh
        h = self.n1(x_t)
        ht = h
        for tau in range(self.conv_k - 1):
            ht = ht + self.conv_taps[tau].view(1, D) * hist[:, tau]

        q0, k0, v0 = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q0.view(B, H, Dh), dim=-1, eps=1e-6)
        beta_l0 = self.beta_head(ht)
        eta_l0 = self.eta_head(ht)

        # Read BEFORE write: r_t = chi_{t-1} @ q_t
        r_t = torch.matmul(chi, qh.unsqueeze(-1)).squeeze(-1)  # (B, H, Dh)
        k_f, v_f, beta_f, eta_f = self._write_ctrl(ht, r_t.reshape(B, D), k0, v0, beta_l0, eta_l0)
        kh = F.normalize(k_f.view(B, H, Dh), dim=-1, eps=1e-6)
        vh = v_f.view(B, H, Dh)

        b_chi = beta_f.view(B, H, 1, 1) * chi
        pred = torch.matmul(b_chi, kh.unsqueeze(-1)).squeeze(-1)
        new_chi = b_chi + torch.matmul((eta_f.unsqueeze(-1) * (vh - pred)).unsqueeze(-1), kh.unsqueeze(-2))
        o = torch.matmul(new_chi, qh.unsqueeze(-1)).squeeze(-1).reshape(B, D)
        hop = F.linear(o, self.w_o)
        if self.use_lag1:
            hop = hop + F.linear(hist[:, 0], self.w_lag1)
        new_hist = torch.cat([h.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        x = x_t + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, -1)) * val, self.w_ff_o), new_hist, new_chi


class PicardDeltaNet(nn.Module):
    """Self-Referential Picard-DeltaNet stack supporting parallel Chunk-Picard & exact 1-pass streaming."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 448,
        d_fb: int | None = None,
        chunk_size: int = 64,
        conv_k: int = 4,
        n_picard: int = 2,
        max_fb_gain: float = 0.5,
        init_fb_gain: float = 0.15,
        v_fb_scale: float = 1.0,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.Dh = d_model // n_heads
        self.n_layers = n_layers
        self.conv_k = conv_k
        self.n_picard = n_picard

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                PicardDeltaBlock(
                    d_model, n_heads, d_ff, d_fb=d_fb, chunk_size=chunk_size, conv_k=conv_k,
                    n_picard=n_picard, max_fb_gain=max_fb_gain, init_fb_gain=init_fb_gain,
                    v_fb_scale=v_fb_scale, use_lag1=use_lag1,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def feedback_gains(self) -> list[float]:
        return [round(blk.feedback_gain(), 4) for blk in self.blocks]

    def forward(self, x: torch.Tensor, n_picard: int | None = None, n_loops=None, return_extras: bool = False):
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, n_picard=n_picard)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, out, h) if return_extras else (logits, zero)

    def init_stream_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        return [
            (
                torch.zeros(batch_size, self.conv_k - 1, self.d_model, device=device, dtype=dtype),
                torch.zeros(batch_size, self.n_heads, self.Dh, self.Dh, device=device, dtype=dtype),
            )
            for _ in self.blocks
        ]

    @torch.no_grad()
    def step_stream(self, tok: torch.Tensor, cache: list):
        h = self.tok_emb(tok)
        new_cache = []
        for idx, blk in enumerate(self.blocks):
            hist, chi = cache[idx]
            h, nh, nc = blk.step_stream(h, hist, chi)
            new_cache.append((nh, nc))
        return self.readout_from_flat(self.norm(h)), new_cache

    @torch.no_grad()
    def forward_exact_stream(self, x: torch.Tensor) -> torch.Tensor:
        """Exact sequential 1-pass evaluation matching bare-metal streaming deployment."""
        B, T = x.shape
        if T == 0:
            return self.tok_emb.weight.new_empty(B, 0, self.vocab_size)
        cache = self.init_stream_cache(B, x.device, dtype=self.tok_emb.weight.dtype)
        outs = []
        for t in range(T):
            lg, cache = self.step_stream(x[:, t], cache)
            outs.append(lg)
        return torch.stack(outs, dim=1)


def self_check() -> None:
    torch.manual_seed(0)
    # 1. Exact pre-write readout identity check: (o - (q.k) u) / beta == chi_{t-1} @ q_t
    B, H, T, Dh = 2, 4, 33, 8
    q = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
    k = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
    v = torch.randn(B, H, T, Dh)
    beta = torch.sigmoid(torch.randn(B, H, T)) * 0.4 + 0.55
    eta = 2.0 * torch.sigmoid(torch.randn(B, H, T))
    chi = torch.zeros(B, H, Dh, Dh)
    r_seq = []
    for t in range(T):
        qt = q[:, :, t]
        kt = k[:, :, t]
        vt = v[:, :, t]
        bt = beta[:, :, t : t + 1].unsqueeze(-1)
        et = eta[:, :, t : t + 1].unsqueeze(-1)
        r_seq.append(torch.matmul(chi, qt.unsqueeze(-1)).squeeze(-1))
        pred = torch.matmul(bt * chi, kt.unsqueeze(-1)).squeeze(-1)
        u_t = et.squeeze(-1) * (vt - pred)
        chi = bt * chi + torch.matmul(u_t.unsqueeze(-1), kt.unsqueeze(-2))
    r_seq = torch.stack(r_seq, dim=2)
    P_log, chi_all, U_all = triton_wy_build_state(k, v, beta, eta, chunk_size=16)
    o = triton_wy_readout(q, k, P_log, chi_all, U_all, chunk_size=16)
    u_tok = extract_u_tokens(U_all, T)
    r_rec = (o - (q * k).sum(dim=-1, keepdim=True) * u_tok) / beta.unsqueeze(-1)
    id_err = (r_seq - r_rec).abs().max().item()
    assert id_err < 1e-4, f"Pre-write identity mismatch: {id_err}"

    # 2. Full model boundaries, causality, Picard contraction, and finite grads
    m = PicardDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, d_fb=32, chunk_size=16, n_picard=2)
    for blk in m.blocks:
        blk.conv_taps.data.normal_(std=0.1)
    m.eval()
    with torch.no_grad():
        for TL in (0, 1, 2, 3, 25):
            xt = torch.randint(0, 32, (2, TL))
            lt, _ = m(xt)
            assert lt.shape == (2, TL, 32) and (TL == 0 or torch.isfinite(lt).all())
        x = torch.randint(0, 32, (2, 24))
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 32
        l1, _ = m(x, n_picard=2)
        l2, _ = m(x2, n_picard=2)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"PicardDelta causality leak: {cdiff}"

        exact = m.forward_exact_stream(x)
        errs = []
        for pi in (0, 1, 2, 3):
            lp, _ = m(x, n_picard=pi)
            errs.append((lp - exact).abs().max().item())
        assert errs[3] < errs[1] < errs[0] and errs[3] < 1e-2, f"Picard failed to contract: {errs}"

    m.train()
    m(x, n_picard=2)[0].pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad PicardDelta.{nm}"

    print(
        f"picard_delta.self_check PASSED | prewrite_id={id_err:.2e} | causal={cdiff:.2e} | "
        f"picard_err=[P0:{errs[0]:.2e}, P1:{errs[1]:.2e}, P2:{errs[2]:.2e}, P3:{errs[3]:.2e}]"
    )


if __name__ == "__main__":
    self_check()
