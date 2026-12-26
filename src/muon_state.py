"""Phase 6 Track 6.1: Muon-State DeltaNet (Test-Time Polar-Orthogonalized Fast-Weight Updates).

Replaces ill-conditioned first-order chunk updates (d_chi = U_c^T @ K_c) with Frobenius-norm-matched
Newton-Schulz polar-whitened updates inside the inter-chunk scan, blended per head via a learned
heterogeneity gate (inspired by HorizonKV's per-head specialization):
  d_eff = (1 - g_h) * d_chi + g_h * polar_ns(d_chi),   g_h = sigmoid(polar_gate[h]).

Supports:
  - polar_cubic_ns:   Y <- 1.5*Y - 0.5*(Y Y^T) Y  (strictly monotonic on [0, 1], zero overshoot)
  - polar_quintic_ns: Y <- a*Y + b*A*Y + c*A^2*Y  (a=3.4445, b=-4.7750, c=2.0315)
Both preserve exact zero (X == 0 -> 0) and exact Frobenius norm ||Y||_F == ||X||_F.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm


def polar_cubic_ns(X: torch.Tensor, steps: int = 2, eps: float = 1e-4) -> torch.Tensor:
    """Differentiable Frobenius-norm-matched cubic Newton-Schulz polar whitening in fp32."""
    Xf = X.float()
    orig_shape = Xf.shape
    m, n = orig_shape[-2], orig_shape[-1]
    frob = Xf.norm(dim=(-2, -1), keepdim=True)
    Y = Xf / (frob + eps)
    transposed = m > n
    if transposed:
        Y = Y.transpose(-1, -2)
    for _ in range(steps):
        A = torch.matmul(Y, Y.transpose(-1, -2))
        Y = 1.5 * Y - 0.5 * torch.matmul(A, Y)
    if transposed:
        Y = Y.transpose(-1, -2)
    y_frob = Y.norm(dim=(-2, -1), keepdim=True)
    out = Y * (frob / (y_frob + 1e-6))
    return out.to(X.dtype)


def polar_quintic_ns(X: torch.Tensor, steps: int = 2, eps: float = 1e-4) -> torch.Tensor:
    """Differentiable Frobenius-norm-matched quintic Newton-Schulz polar whitening in fp32."""
    a, b, c = 3.4445, -4.7750, 2.0315
    Xf = X.float()
    m, n = Xf.shape[-2], Xf.shape[-1]
    frob = Xf.norm(dim=(-2, -1), keepdim=True)
    Y = Xf / (frob + eps)
    transposed = m > n
    if transposed:
        Y = Y.transpose(-1, -2)
    for _ in range(steps):
        A = torch.matmul(Y, Y.transpose(-1, -2))
        B = b * A + c * torch.matmul(A, A)
        Y = a * Y + torch.matmul(B, Y)
    if transposed:
        Y = Y.transpose(-1, -2)
    y_frob = Y.norm(dim=(-2, -1), keepdim=True)
    out = Y * (frob / (y_frob + 1e-6))
    return out.to(X.dtype)


def muon_state_wy_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    polar_gate: torch.Tensor | None = None,
    mode: str = "cubic",
    ns_steps: int = 2,
    chunk_size: int = 32,
    chi_init: torch.Tensor | None = None,
    return_state: bool = False,
):
    """Exact chunked WY Delta-Rule with optional Test-Time Muon polar whitening per chunk."""
    assert mode in ("none", "cubic", "quintic"), f"Unknown polar mode: {mode}"
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if T == 0:
        empty = v.new_empty(B, H, 0, Dv)
        return (empty, chi_init) if return_state else empty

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
    device, in_dtype = q.device, q.dtype

    q_c = q.view(B, H, n_chunks, L, Dk)
    k_c = k.view(B, H, n_chunks, L, Dk)
    v_c = v.view(B, H, n_chunks, L, Dv)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0)
        e_c = eta.float().view(B, H, n_chunks, L)
        k_f, v_f, q_f = k_c.float(), v_c.float(), q_c.float()

        log_P = torch.cumsum(torch.log(b_c), dim=-1)
        P_f = torch.exp(log_P)
        tril_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
        strict_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        diff = (log_P.unsqueeze(-1) - log_P.unsqueeze(-2)).clamp(max=0.0)
        gamma_tril_f = torch.exp(diff) * tril_mask
        gamma_strict_f = torch.exp(diff) * strict_mask
        eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, 1, L, L)

        kk = torch.matmul(k_f, k_f.transpose(-1, -2))
        M = eye + e_c.unsqueeze(-1) * gamma_strict_f * kk
        rhs = torch.cat([(e_c * P_f).unsqueeze(-1) * k_f, e_c.unsqueeze(-1) * v_f], dim=-1)
        sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        W_f, U0_f = sol.split([Dk, Dv], dim=-1)
        p_end_f = P_f[..., -1:].unsqueeze(-1)
        k_scaled_f = k_f * torch.exp((log_P[..., -1:] - log_P).clamp(max=0.0)).unsqueeze(-1)
        qk_g = torch.matmul(q_f, k_f.transpose(-1, -2)) * gamma_tril_f

        if chi_init is None:
            chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=torch.float32)
        else:
            chi = chi_init.float().contiguous()

        polar_fn = polar_cubic_ns if mode == "cubic" else polar_quintic_ns
        if mode != "none":
            if polar_gate is None:
                g = torch.full((1, H, 1, 1), 0.5, device=device, dtype=torch.float32)
            else:
                g = torch.sigmoid(polar_gate.float()).view(1, H, 1, 1)

        U_list, chi_list = [], []
        for c in range(n_chunks):
            chi_list.append(chi)
            uc = U0_f[:, :, c] - torch.matmul(W_f[:, :, c], chi.transpose(-1, -2))
            U_list.append(uc)
            d_chi = torch.matmul(uc.transpose(-1, -2), k_scaled_f[:, :, c])
            if mode != "none":
                d_wh = polar_fn(d_chi, steps=ns_steps)
                d_eff = (1.0 - g) * d_chi + g * d_wh
            else:
                d_eff = d_chi
            chi = p_end_f[:, :, c] * chi + d_eff

        U_all = torch.stack(U_list, dim=2)
        chi_all = torch.stack(chi_list, dim=2)
        o_prev = P_f.unsqueeze(-1) * torch.matmul(q_f, chi_all.transpose(-1, -2))
        o_intra = torch.matmul(qk_g, U_all)
        out = (o_prev + o_intra).reshape(B, H, T_pad, Dv)[:, :, :T].to(in_dtype)

    return (out, chi) if return_state else out


class MuonStateDeltaBlock(nn.Module):
    """TrueDense-k1 block upgraded with Test-Time Muon polar-whitened chunk state updates."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        ff_expand: float = 1.60,
        chunk_size: int = 32,
        conv_k: int = 4,
        polar_mode: str = "cubic",
        ns_steps: int = 2,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert polar_mode in ("none", "cubic", "quintic")
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.polar_mode = polar_mode
        self.ns_steps = ns_steps
        self.use_lag1 = use_lag1

        self.n1 = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        self.w_qkv = nn.Parameter(torch.randn(3 * d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        if polar_mode != "none":
            self.polar_gate = nn.Parameter(torch.zeros(n_heads))  # starts balanced at sigmoid(0)=0.5
        else:
            self.register_parameter("polar_gate", None)

        self.n2 = RMSNorm(d_model)
        d_ff = int(round(d_model * ff_expand))
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def forward(self, x: torch.Tensor, state: tuple | None = None):
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        h = self.n1(x)
        if state is not None:
            hist_in, chi_in = state
        else:
            hist_in, chi_in = None, None

        if hist_in is not None:
            h_ext = torch.cat([hist_in, h], dim=1)
            ht = h
            for tau in range(1, self.conv_k):
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * h_ext[:, self.conv_k - 1 - tau : self.conv_k - 1 - tau + T]
            h_lag1 = h_ext[:, self.conv_k - 2 : self.conv_k - 2 + T]
        else:
            ht = h
            for tau in range(1, self.conv_k):
                if tau < T:
                    ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)
            h_lag1 = F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0) if T > 1 else torch.zeros_like(h)

        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.01, 2.0)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v.view(B, T, H, Dh).transpose(1, 2)

        o, chi_out = muon_state_wy_delta_rule(
            qh, kh, vh, beta, eta,
            polar_gate=self.polar_gate, mode=self.polar_mode, ns_steps=self.ns_steps,
            chunk_size=self.chunk_size, chi_init=chi_in, return_state=True,
        )
        o = o.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o, self.w_o) + (F.linear(h_lag1, self.w_lag1) if self.use_lag1 else 0.0)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        out = x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

        if state is None:
            return out
        if hist_in is not None:
            h_save = torch.cat([hist_in, h], dim=1)[:, -(self.conv_k - 1) :].detach()
        elif T >= self.conv_k - 1:
            h_save = h[:, -(self.conv_k - 1) :].detach()
        else:
            h_save = F.pad(h, (0, 0, self.conv_k - 1 - T, 0), value=0.0).detach()
        return out, (h_save, chi_out.detach())


class MuonStateDeltaNet(nn.Module):
    """TrueDense-k1 stack with Test-Time Muon polar-whitened fast-weight chunk updates."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 368,
        n_heads: int = 8,
        n_layers: int = 6,
        ff_expand: float = 1.60,
        chunk_size: int = 32,
        conv_k: int = 4,
        polar_mode: str = "cubic",
        ns_steps: int = 2,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.chunk_size = chunk_size
        self.polar_mode = polar_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                MuonStateDeltaBlock(
                    d_model, n_heads, ff_expand, chunk_size, conv_k,
                    polar_mode=polar_mode, ns_steps=ns_steps, use_lag1=use_lag1,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def mean_polar_gates(self) -> list[float]:
        out = []
        for blk in self.blocks:
            if blk.polar_gate is not None:
                out.append(round(torch.sigmoid(blk.polar_gate).mean().item(), 3))
        return out

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, out, h) if return_extras else (logits, zero)

    @torch.no_grad()
    def segment_stream(self, x: torch.Tensor, state: list | None = None):
        """Exact chunk-aligned streaming across arbitrary sequence lengths."""
        h = self.tok_emb(x)
        new_state = []
        for idx, blk in enumerate(self.blocks):
            st_i = (None, None) if state is None else state[idx]
            h, nst = blk(h, state=st_i)
            new_state.append(nst)
        return self.readout_from_flat(self.norm(h)), new_state


def self_check() -> None:
    torch.manual_seed(0)
    # 1. Exact zero preservation & Frobenius norm matching on Cubic & Quintic NS
    z = torch.zeros(2, 4, 16, 16)
    assert polar_cubic_ns(z).abs().max().item() == 0.0
    assert polar_quintic_ns(z).abs().max().item() == 0.0
    X = torch.randn(2, 4, 16, 24)
    Xt = torch.randn(2, 4, 24, 16)
    for fn, name in ((polar_cubic_ns, "cubic"), (polar_quintic_ns, "quintic")):
        for M in (X, Xt):
            Y = fn(M, steps=2)
            err = (Y.norm(dim=(-2, -1)) - M.norm(dim=(-2, -1))).abs().max().item()
            assert err < 1e-4, f"{name} Frobenius mismatch: {err}"

    # 2. Full model: T=0..3 boundaries, strict causality, chunk-segment streaming parity, finite grads
    for mode in ("cubic", "quintic"):
        m = MuonStateDeltaNet(32, d_model=32, n_heads=4, n_layers=2, ff_expand=1.5, chunk_size=16, polar_mode=mode)
        for blk in m.blocks:
            blk.conv_taps.data.normal_(std=0.1)
        m.eval()
        with torch.no_grad():
            for T in (0, 1, 2, 3, 25):
                xt = torch.randint(0, 32, (2, T))
                lt, _ = m(xt)
                assert lt.shape == (2, T, 32) and (T == 0 or torch.isfinite(lt).all())
            x = torch.randint(0, 32, (2, 48))
            x2 = x.clone()
            x2[:, 24:] = (x2[:, 24:] + 1) % 32
            l1, _ = m(x)
            l2, _ = m(x2)
            cdiff = (l1[:, :24] - l2[:, :24]).abs().max().item()
            assert cdiff < 1e-5, f"MuonState({mode}) causality leak: {cdiff}"

            # 3 exact chunks of 16 == 1 pass of 48
            st = None
            segs = []
            for s0 in range(0, 48, 16):
                ls, st = m.segment_stream(x[:, s0 : s0 + 16], state=st)
                segs.append(ls)
            serr = (torch.cat(segs, dim=1) - l1).abs().max().item()
            assert serr < 1e-4, f"MuonState({mode}) chunk-stream mismatch: {serr}"

        m.train()
        m(x)[0].pow(2).mean().backward()
        for nm, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {mode}.{nm}"

    print(f"muon_state.self_check PASSED | causal={cdiff:.2e} | seg_stream={serr:.2e} | frob_err<1e-4")


if __name__ == "__main__":
    self_check()
