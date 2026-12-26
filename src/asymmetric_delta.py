"""Phase 6 Track 6.2: Asymmetric Nonlinear Feature-Lifted Triton DeltaNet (Poly2 / SwiGLU-Lift).

Exploits triton_wy's asymmetric key/value support (Dk > Dv, Dk <= 128) to keep full d_model width
and value dimension Dv = d_model // n_heads while lifting ONLY keys/queries onto a higher-dimensional
nonlinear unit sphere phi(u) in S^{Dk - 1}:
  - poly2:  M = Dk - Dv; quad = (u @ W_a^T) * (u @ W_b^T); phi(u) = norm([u, s * quad])
  - swiglu: phi(u) = norm(SiLU(gamma * (u @ W_g^T) - b_g) * (gamma * (u @ W_u^T)))

Optionally composes directly with Track 6.1's Test-Time Muon polar-whitened updates (polar_mode).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deltaspin import chunked_delta_spin_field
from models import RMSNorm
from muon_state import muon_state_wy_delta_rule


class AsymmetricLiftBlock(nn.Module):
    """TrueDense-k1 block with asymmetric nonlinear (Dk > Dv) key/query lift + optional Muon-State."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        lift_type: str = "poly2",
        lift_mult: int = 2,
        ff_expand: float = 1.60,
        chunk_size: int = 32,
        conv_k: int = 4,
        polar_mode: str = "none",
        ns_steps: int = 2,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert lift_type in ("poly2", "swiglu")
        assert lift_mult >= 2
        assert polar_mode in ("none", "cubic", "quintic")
        self.D = d_model
        self.H = n_heads
        self.Dv = d_model // n_heads
        self.Dk = self.Dv * lift_mult
        self.lift_type = lift_type
        self.lift_mult = lift_mult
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

        # Tiny per-head nonlinear feature lift shared between Q and K so lifted keys/queries align!
        if lift_type == "poly2":
            M = self.Dk - self.Dv
            sl = 1.0 / math.sqrt(self.Dv)
            self.lift_a = nn.Parameter(torch.randn(n_heads, M, self.Dv) * sl)
            self.lift_b = nn.Parameter(torch.randn(n_heads, M, self.Dv) * sl)
            self.quad_scale = nn.Parameter(torch.full((n_heads,), 0.5))
        else:
            sl = 1.0 / math.sqrt(self.Dv)
            self.lift_g = nn.Parameter(torch.randn(n_heads, self.Dk, self.Dv) * sl)
            self.lift_u = nn.Parameter(torch.randn(n_heads, self.Dk, self.Dv) * sl)
            self.lift_bg = nn.Parameter(torch.full((n_heads, self.Dk), 0.25))
            self.raw_lift_gamma = nn.Parameter(torch.full((n_heads,), math.log(math.expm1(max(math.sqrt(self.Dv) * 0.5, 1.0)))))

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        if polar_mode != "none":
            self.polar_gate = nn.Parameter(torch.zeros(n_heads))
        else:
            self.register_parameter("polar_gate", None)

        self.n2 = RMSNorm(d_model)
        d_ff = int(round(d_model * ff_expand))
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def _lift(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, H, ..., Dv) unit-normalized -> phi(u): (B, H, ..., Dk) unit-normalized
        u_n = F.normalize(u, dim=-1, eps=1e-6)
        if self.lift_type == "poly2":
            if u_n.ndim == 4:
                pa = torch.einsum("bhtd,hmd->bhtm", u_n, self.lift_a.to(u_n.dtype))
                pb = torch.einsum("bhtd,hmd->bhtm", u_n, self.lift_b.to(u_n.dtype))
                qs = self.quad_scale.to(u_n.dtype).view(1, self.H, 1, 1)
            else:
                pa = torch.einsum("bhd,hmd->bhm", u_n, self.lift_a.to(u_n.dtype))
                pb = torch.einsum("bhd,hmd->bhm", u_n, self.lift_b.to(u_n.dtype))
                qs = self.quad_scale.to(u_n.dtype).view(1, self.H, 1)
            quad = pa * pb * qs
            return F.normalize(torch.cat([u_n, quad], dim=-1), dim=-1, eps=1e-6)
        gam_v = F.softplus(self.raw_lift_gamma) + 0.5
        if u_n.ndim == 4:
            gam = gam_v.to(u_n.dtype).view(1, self.H, 1, 1)
            bg = self.lift_bg.to(u_n.dtype).view(1, self.H, 1, self.Dk)
            ag = gam * torch.einsum("bhtd,hmd->bhtm", u_n, self.lift_g.to(u_n.dtype)) - bg
            au = gam * torch.einsum("bhtd,hmd->bhtm", u_n, self.lift_u.to(u_n.dtype))
        else:
            gam = gam_v.to(u_n.dtype).view(1, self.H, 1)
            bg = self.lift_bg.to(u_n.dtype).view(1, self.H, self.Dk)
            ag = gam * torch.einsum("bhd,hmd->bhm", u_n, self.lift_g.to(u_n.dtype)) - bg
            au = gam * torch.einsum("bhd,hmd->bhm", u_n, self.lift_u.to(u_n.dtype))
        return F.normalize(F.silu(ag) * au, dim=-1, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dv = self.H, self.Dv
        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)

        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.01, 2.0)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = self._lift(q.view(B, T, H, Dv).transpose(1, 2))
        kh = self._lift(k.view(B, T, H, Dv).transpose(1, 2))
        vh = v.view(B, T, H, Dv).transpose(1, 2)

        if self.polar_mode == "none":
            o = chunked_delta_spin_field(qh, kh, vh, beta, eta, chunk_size=self.chunk_size)
        else:
            o = muon_state_wy_delta_rule(
                qh, kh, vh, beta, eta,
                polar_gate=self.polar_gate, mode=self.polar_mode,
                ns_steps=self.ns_steps, chunk_size=self.chunk_size,
            )
        o = o.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

    @torch.no_grad()
    def step_stream(self, x_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor):
        """Exact O(1) streaming step for polar_mode == 'none' (state size H * Dv * Dk)."""
        assert self.polar_mode == "none", "Use chunked segment streaming when polar_mode != 'none'"
        B, D = x_t.shape
        H, Dv = self.H, self.Dv
        h = self.n1(x_t)
        ht = h
        for tau in range(self.conv_k - 1):
            ht = ht + self.conv_taps[tau].view(1, D) * hist[:, tau]
        beta = torch.sigmoid(self.beta_head(ht)).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).clamp(0.01, 2.0)
        q, k, v = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = self._lift(q.view(B, H, Dv))
        kh = self._lift(k.view(B, H, Dv))
        vh = v.view(B, H, Dv)

        b_chi = beta.view(B, H, 1, 1) * chi
        pred = torch.matmul(b_chi, kh.unsqueeze(-1)).squeeze(-1)
        new_chi = b_chi + torch.matmul((eta.unsqueeze(-1) * (vh - pred)).unsqueeze(-1), kh.unsqueeze(-2))
        o = torch.matmul(new_chi, qh.unsqueeze(-1)).squeeze(-1).reshape(B, D)
        hop = F.linear(o, self.w_o) + (F.linear(hist[:, 0], self.w_lag1) if self.use_lag1 else 0.0)
        new_hist = torch.cat([h.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        x = x_t + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, -1)) * val, self.w_ff_o), new_hist, new_chi


class AsymmetricLiftDeltaNet(nn.Module):
    """TrueDense-k1 stack with asymmetric nonlinear (Dk > Dv) Triton WY keys/queries."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 368,
        n_heads: int = 8,
        n_layers: int = 6,
        lift_type: str = "poly2",
        lift_mult: int = 2,
        ff_expand: float = 1.60,
        chunk_size: int = 64,
        conv_k: int = 4,
        polar_mode: str = "none",
        ns_steps: int = 2,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.Dv = d_model // n_heads
        self.Dk = self.Dv * lift_mult
        self.n_layers = n_layers
        self.conv_k = conv_k
        self.polar_mode = polar_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                AsymmetricLiftBlock(
                    d_model, n_heads, lift_type, lift_mult, ff_expand,
                    chunk_size, conv_k, polar_mode, ns_steps, use_lag1,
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

    def init_stream_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        return [
            (
                torch.zeros(batch_size, self.conv_k - 1, self.d_model, device=device, dtype=dtype),
                torch.zeros(batch_size, self.n_heads, self.Dv, self.Dk, device=device, dtype=dtype),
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


def self_check() -> None:
    torch.manual_seed(0)
    # 1. Explicit asymmetric Triton WY check on CUDA (Dk > Dv)
    tri_msg = "CPU-only"
    if torch.cuda.is_available():
        from triton_wy import TRITON_AVAILABLE, triton_wy_delta_rule, wy_delta_rule_ref

        if TRITON_AVAILABLE:
            max_fp, max_bf = 0.0, 0.0
            for Dk, Dv, L in ((64, 32, 32), (92, 46, 64)):
                # fp32 (only run Dk=64, Dv=32 to avoid 128x64 fp32 shared mem on consumer laptop)
                if Dk <= 64:
                    q = F.normalize(torch.randn(2, 4, 97, Dk, device="cuda"), dim=-1).requires_grad_(True)
                    k = F.normalize(torch.randn(2, 4, 97, Dk, device="cuda"), dim=-1).requires_grad_(True)
                    v = torch.randn(2, 4, 97, Dv, device="cuda", requires_grad=True)
                    b = (torch.sigmoid(torch.randn(2, 4, 97, device="cuda")) * 0.3 + 0.65).detach().requires_grad_(True)
                    e = (2.0 * torch.sigmoid(torch.randn(2, 4, 97, device="cuda"))).detach().requires_grad_(True)
                    go = torch.randn(2, 4, 97, Dv, device="cuda")
                    ir = [t.detach().clone().requires_grad_(True) for t in (q, k, v, b, e)]
                    or_ = wy_delta_rule_ref(*ir, chunk_size=L); (or_ * go).sum().backward()
                    ot_ = triton_wy_delta_rule(q, k, v, b, e, chunk_size=L); (ot_ * go).sum().backward()
                    max_fp = max(max_fp, (or_ - ot_).abs().max().item())
                    max_fp = max(max_fp, max((a.grad - c.grad).abs().max().item() for a, c in zip(ir, (q, k, v, b, e))))
                    assert max_fp < 1e-4, f"Asym fp32 mismatch ({Dk},{Dv}): {max_fp}"

                # bf16 autocast parity (including Dk=92, Dv=46 used at 8.2M!)
                q = F.normalize(torch.randn(2, 4, 128, Dk, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
                k = F.normalize(torch.randn(2, 4, 128, Dk, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
                v = torch.randn(2, 4, 128, Dv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                b = (torch.sigmoid(torch.randn(2, 4, 128, device="cuda")) * 0.3 + 0.65).bfloat16().detach().requires_grad_(True)
                e = (2.0 * torch.sigmoid(torch.randn(2, 4, 128, device="cuda"))).bfloat16().detach().requires_grad_(True)
                go = torch.randn(2, 4, 128, Dv, device="cuda", dtype=torch.bfloat16)
                ir = [t.detach().clone().requires_grad_(True) for t in (q, k, v, b, e)]
                or_ = wy_delta_rule_ref(*ir, chunk_size=L); (or_ * go).sum().backward()
                ot_ = triton_wy_delta_rule(q, k, v, b, e, chunk_size=L); (ot_ * go).sum().backward()
                frel = (or_.float() - ot_.float()).abs().max().item() / max(or_.float().abs().max().item(), 1.0)
                grel = max((a.grad.float() - c.grad.float()).abs().max().item() / max(a.grad.float().abs().max().item(), 1.0) for a, c in zip(ir, (q, k, v, b, e)))
                max_bf = max(max_bf, frel, grel)
                assert frel < 1.5e-2 and grel < 2.0e-2, f"Asym bf16 mismatch ({Dk},{Dv}): f={frel:.2e} g={grel:.2e}"
            tri_msg = f"asym_fp32={max_fp:.2e},asym_bf16_rel={max_bf:.2e}"

    # 2. Full model checks: poly2, swiglu, poly2+cubic combo
    for lift, pmode in (("poly2", "none"), ("swiglu", "none"), ("poly2", "cubic")):
        m = AsymmetricLiftDeltaNet(32, d_model=32, n_heads=4, n_layers=2, lift_type=lift, lift_mult=2, ff_expand=1.5, chunk_size=16, polar_mode=pmode)
        for blk in m.blocks:
            blk.conv_taps.data.normal_(std=0.1)
        m.eval()
        with torch.no_grad():
            for T in (0, 1, 2, 3, 25):
                xt = torch.randint(0, 32, (2, T))
                lt, _ = m(xt)
                assert lt.shape == (2, T, 32) and (T == 0 or torch.isfinite(lt).all())
            x = torch.randint(0, 32, (2, 24))
            x2 = x.clone()
            x2[:, 12:] = (x2[:, 12:] + 1) % 32
            l1, _ = m(x)
            l2, _ = m(x2)
            cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
            assert cdiff < 1e-5, f"Asym({lift},{pmode}) causality leak: {cdiff}"
            if pmode == "none":
                cache = m.init_stream_cache(2, x.device)
                s_outs = []
                for t in range(24):
                    lt, cache = m.step_stream(x[:, t], cache)
                    s_outs.append(lt)
                serr = (torch.stack(s_outs, dim=1) - l1).abs().max().item()
                assert serr < 1e-4, f"Asym({lift}) stream mismatch: {serr}"
        m.train()
        m(x)[0].pow(2).mean().backward()
        for nm, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad Asym({lift},{pmode}).{nm}"

    print(f"asymmetric_delta.self_check PASSED | {tri_msg} | causal={cdiff:.2e} | stream={serr:.2e}")


if __name__ == "__main__":
    self_check()
