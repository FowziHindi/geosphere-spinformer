"""Phase 7 Pillar 7B: Resolvent-DeltaNet (Zero-Write Multi-Hop Readout on Fixed O(1) State).

Breaks the 1-hop-per-layer retrieval depth ceiling of both Transformers and standard linear-state
models. Exploits Householder DeltaNet's spectral bound ||chi_t||_2 <= 1 to build the causal memory
state (P_log, chi_all, U_all) ONCE and then iterate M zero-write, read-only pointer hops directly
on the same fixed state via composable triton_wy_readout:
    q_t^{(m+1)} = norm(W_hop @ norm(o_t^{(m)}) + g_res * q_t^{(m)})
    o_t^{(m+1)} = chi_t @ q_t^{(m+1)}
A leaf-aware halting gate fed both o_t^{(m)} and ||o_t^{(m)}||_2 stops updating when a chain
terminates (since leaves have no outgoing edge, ||chi_t @ q_leaf||_2 -> 0).
Extra test-time hops add zero state bytes and skip the WY solve/scan completely.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm
from triton_wy import triton_wy_build_state, triton_wy_readout


class ResolventDeltaBlock(nn.Module):
    """TrueDense-k1 block with M zero-write multi-hop readouts over a single cached WY state."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 512,
        chunk_size: int = 64,
        conv_k: int = 4,
        n_hops: int = 2,
        stochastic_hops: bool = False,
        hop_choices: tuple[int, ...] = (1, 2, 3),
        init_res_gate: float = 0.15,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        assert n_hops >= 1
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.d_ff = d_ff
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.n_hops = n_hops
        self.stochastic_hops = stochastic_hops
        self.hop_choices = hop_choices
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

        # Zero-write multi-hop query transition + leaf-aware halting gate
        self.hop_norm = RMSNorm(d_model)
        self.w_hop = nn.Parameter(torch.randn(d_model, d_model) * s)
        g_logit = math.log(init_res_gate / (1.0 - init_res_gate))
        self.raw_res_gate = nn.Parameter(torch.full((n_heads,), g_logit))
        self.halt_head = nn.Linear(d_model + n_heads, n_heads, bias=True)
        nn.init.zeros_(self.halt_head.weight)
        nn.init.zeros_(self.halt_head.bias)

        self.n2 = RMSNorm(d_model)
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def _choose_hops(self, n_hops: int | None) -> int:
        if n_hops is not None:
            return n_hops
        if self.training and self.stochastic_hops:
            idx = int(torch.randint(0, len(self.hop_choices), (1,)).item())
            return self.hop_choices[idx]
        return self.n_hops

    def forward(self, x: torch.Tensor, n_hops: int | None = None) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        if T == 0:
            return x.clone()
        M = self._choose_hops(n_hops)

        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)

        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.01, 2.0)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v.view(B, T, H, Dh).transpose(1, 2)

        # Build causal state ONCE
        P_log, chi_all, U_all = triton_wy_build_state(kh, vh, beta, eta, chunk_size=self.chunk_size)

        # Hop 0
        q_cur = qh
        o_prev = triton_wy_readout(q_cur, kh, P_log, chi_all, U_all, chunk_size=self.chunk_size)
        o_out = o_prev
        res_g = torch.sigmoid(self.raw_res_gate).to(qh.dtype).view(1, H, 1, 1)

        # Zero-write read-only hops m = 1 .. M-1
        for _ in range(1, M):
            o_prev_flat = o_prev.transpose(1, 2).reshape(B, T, D)
            q_next_flat = F.linear(self.hop_norm(o_prev_flat), self.w_hop)
            q_next = q_next_flat.view(B, T, H, Dh).transpose(1, 2)
            q_cur = F.normalize(q_next + res_g * q_cur, dim=-1, eps=1e-6)
            o_m = triton_wy_readout(q_cur, kh, P_log, chi_all, U_all, chunk_size=self.chunk_size)

            o_m_flat = o_m.transpose(1, 2).reshape(B, T, D)
            o_m_norms = o_m.float().norm(dim=-1).transpose(1, 2).to(o_m.dtype)  # (B, T, H)
            u_m = torch.sigmoid(self.halt_head(torch.cat([o_m_flat, o_m_norms], dim=-1))).transpose(1, 2).unsqueeze(-1)
            o_out = (1.0 - u_m) * o_out + u_m * o_m
            o_prev = o_m

        o_flat = o_out.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o_flat, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

    @torch.no_grad()
    def step_stream(self, x_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor, n_hops: int | None = None):
        """Exact O(1)-state streaming step: updates chi ONCE, runs M cheap matvec readouts."""
        B, D = x_t.shape
        H, Dh = self.H, self.Dh
        M = self.n_hops if n_hops is None else n_hops
        h = self.n1(x_t)
        ht = h
        for tau in range(self.conv_k - 1):
            ht = ht + self.conv_taps[tau].view(1, D) * hist[:, tau]
        beta = torch.sigmoid(self.beta_head(ht)).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).clamp(0.01, 2.0)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, H, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, H, Dh), dim=-1, eps=1e-6)
        vh = v.view(B, H, Dh)

        b_chi = beta.view(B, H, 1, 1) * chi
        pred = torch.matmul(b_chi, kh.unsqueeze(-1)).squeeze(-1)
        new_chi = b_chi + torch.matmul((eta.unsqueeze(-1) * (vh - pred)).unsqueeze(-1), kh.unsqueeze(-2))

        q_cur = qh
        o_prev = torch.matmul(new_chi, q_cur.unsqueeze(-1)).squeeze(-1)
        o_out = o_prev
        res_g = torch.sigmoid(self.raw_res_gate).to(qh.dtype).view(1, H, 1)
        for _ in range(1, M):
            q_next_flat = F.linear(self.hop_norm(o_prev.reshape(B, D)), self.w_hop)
            q_cur = F.normalize(q_next_flat.view(B, H, Dh) + res_g * q_cur, dim=-1, eps=1e-6)
            o_m = torch.matmul(new_chi, q_cur.unsqueeze(-1)).squeeze(-1)
            o_m_norms = o_m.float().norm(dim=-1).to(o_m.dtype)
            u_m = torch.sigmoid(self.halt_head(torch.cat([o_m.reshape(B, D), o_m_norms], dim=-1))).unsqueeze(-1)
            o_out = (1.0 - u_m) * o_out + u_m * o_m
            o_prev = o_m

        hop = F.linear(o_out.reshape(B, D), self.w_o)
        if self.use_lag1:
            hop = hop + F.linear(hist[:, 0], self.w_lag1)
        new_hist = torch.cat([h.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        x = x_t + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, -1)) * val, self.w_ff_o), new_hist, new_chi


class ResolventDeltaNet(nn.Module):
    """Resolvent-DeltaNet stack supporting variable test-time hop depth M with 0 extra state bytes."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 448,
        chunk_size: int = 64,
        conv_k: int = 4,
        n_hops: int = 2,
        stochastic_hops: bool = False,
        hop_choices: tuple[int, ...] = (1, 2, 3),
        init_res_gate: float = 0.15,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.Dh = d_model // n_heads
        self.n_layers = n_layers
        self.conv_k = conv_k
        self.n_hops = n_hops

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                ResolventDeltaBlock(
                    d_model, n_heads, d_ff, chunk_size=chunk_size, conv_k=conv_k,
                    n_hops=n_hops, stochastic_hops=stochastic_hops, hop_choices=hop_choices,
                    init_res_gate=init_res_gate, use_lag1=use_lag1,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def mean_res_gates(self) -> list[float]:
        return [round(torch.sigmoid(blk.raw_res_gate).mean().item(), 3) for blk in self.blocks]

    def forward(self, x: torch.Tensor, n_hops: int | None = None, n_loops=None, return_extras: bool = False):
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, n_hops=n_hops)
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
    def step_stream(self, tok: torch.Tensor, cache: list, n_hops: int | None = None):
        h = self.tok_emb(tok)
        new_cache = []
        for idx, blk in enumerate(self.blocks):
            hist, chi = cache[idx]
            h, nh, nc = blk.step_stream(h, hist, chi, n_hops=n_hops)
            new_cache.append((nh, nc))
        return self.readout_from_flat(self.norm(h)), new_cache


def self_check() -> None:
    torch.manual_seed(0)
    m = ResolventDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, n_hops=4)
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
        l1, _ = m(x, n_hops=4)
        l2, _ = m(x2, n_hops=4)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"Resolvent causality leak: {cdiff}"

        max_serr = 0.0
        state_bytes = None
        for mh in (1, 2, 4):
            lp, _ = m(x, n_hops=mh)
            cache = m.init_stream_cache(2, x.device)
            cur_bytes = sum(h.numel() + c.numel() for h, c in cache)
            if state_bytes is None:
                state_bytes = cur_bytes
            else:
                assert cur_bytes == state_bytes, f"State bytes grew with M={mh}!"
            s_outs = []
            for t in range(24):
                lt, cache = m.step_stream(x[:, t], cache, n_hops=mh)
                s_outs.append(lt)
            serr = (torch.stack(s_outs, dim=1) - lp).abs().max().item()
            max_serr = max(max_serr, serr)
            assert serr < 1e-4, f"Resolvent stream mismatch M={mh}: {serr}"

    m.train()
    m(x, n_hops=4)[0].pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad Resolvent.{nm}"

    print(f"resolvent_delta.self_check PASSED | causal={cdiff:.2e} | stream_M124={max_serr:.2e} | state_elems={state_bytes}")


if __name__ == "__main__":
    self_check()
