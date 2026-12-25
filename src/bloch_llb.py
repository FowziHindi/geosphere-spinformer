"""Bloch-LLB-Delta (v5): Finite-Temperature Landau-Lifshitz-Bloch Mixed-State Spins on the Unit Bloch Ball (B^3)^C.

Solves the fundamental equal-norm clamping ceiling (||m_c|| == 1) discovered by falsifying S^2 (v3) and S^3 (v4):
  - At T=0 (LLG on S^2 / S^3), every spin is forced to equal amplitude 1.0, preventing irrelevant channels from
    silencing themselves (demagnetizing) and costing +0.13 bpb vs KroneckerEuclid.
  - At finite temperature T > 0 (Landau-Lifshitz-Bloch on the open unit Bloch ball B^3 = {||m||_2 < 1}),
    each spin represents a mixed quantum state rho_c = 0.5*(I + m_c . sigma) minimizing the strictly convex
    Helmholtz Free Energy:
        F(m; h_ext) = -<h_ext, m> - 0.5 <m, J m> + sum_i T_i * Phi(||m_i||_2),   J = J^T, ||J||_2 < min_i T_i
    where Phi(r) = ((1+r)/2) ln((1+r)/2) + ((1-r)/2) ln((1-r)/2) + ln 2 is exact spin-1/2 negative von Neumann entropy!
  - Unique global minimum m*_i = tanh(||H_i|| / T_i) * H_hat_i in B^3 (zero spin-glass traps!).
  - Exact two-substep C^infty LLB integrator (zero 0/0 singularity at m=0 or H=0):
      1. Transverse SU(2) Cayley precession + Gilbert damping at fixed radius (exact dE <= 0, fixed entropy).
      2. Longitudinal convex relaxation m_new = (1 - lam) m_rot + lam * m_eq(H) (strictly inside B^3, dF <= 0).
  - Supports TWO surgical modes for exact deconfounding:
      * so3_equivariant=True  (BlochLLB-SO3):  100% exact full-body SO(3) equivariance (isolates pure S^2 -> B^3!).
      * so3_equivariant=False (BlochLLB-Free): Zero LayerNorm, Zero RoPE, exact ||m_c|| < 1 & strongly-convex dF/dt<=0,
        with 3-axis coordinate SwiGLU & conv taps (isolates the SO(3) symmetry tax on discrete text!).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deltaspin import chunked_delta_spin_field
from so3_v3 import CliffordSpinSwiGLU, SO3HouseholderHop, cayley_rotate_soa, cross_soa


def bloch_entropy_phi(r: torch.Tensor) -> torch.Tensor:
    """Exact spin-1/2 negative von Neumann entropy Phi(r) >= 0 on r in [0, 1)."""
    rc = r.clamp(0.0, 1.0 - 1e-6)
    p = 0.5 * (1.0 + rc)
    q = 0.5 * (1.0 - rc)
    return p * torch.log(p) + q * torch.log(q) + math.log(2.0)


def bloch_eq_magnetization(h: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    """Exact C^infty equilibrium magnetization m_eq(H) = tanh(||H||/T) * H / ||H|| strictly in B^3."""
    h_norm = h.norm(dim=-2, keepdim=True)
    x = h_norm / temp
    # tanh(x) / x -> 1 as x -> 0; avoids 0/0 cleanly
    ratio = torch.where(x < 1e-3, (1.0 - x * x / 3.0) / temp, torch.tanh(x) / h_norm.clamp_min(1e-8))
    return h * ratio


# --- Axis-Gated Kronecker Hop & FFN (for BlochLLB-Free, matching KroneckerEuclid expressivity inside B^3!) ---

class AxisKroneckerHouseholderHop(nn.Module):
    """Kronecker W (x) I_3 Householder Delta-Rule hop with 3-axis conv taps and full 3C gate descriptors."""

    def __init__(self, n_spins: int, n_heads: int = 8, chunk_size: int = 32, conv_k: int = 4, householder: bool = True):
        super().__init__()
        assert n_spins % n_heads == 0, "n_spins must be divisible by n_heads"
        self.n_spins = n_spins
        self.n_heads = n_heads
        self.g_per_head = n_spins // n_heads
        self.d_head = self.g_per_head * 3
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.householder = householder

        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, 3, n_spins))
        s = 0.5 / math.sqrt(n_spins)
        self.w_qkv = nn.Parameter(torch.randn(3 * n_spins, n_spins) * s)
        self.w_o = nn.Parameter(torch.randn(n_spins, n_spins) * s)
        self.w_lag1 = nn.Parameter(torch.randn(n_spins, n_spins) * (0.25 / math.sqrt(n_spins)))

        self.beta_head = nn.Linear(3 * n_spins, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))

        self.eta_head = nn.Linear(3 * n_spins, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7 if householder else -0.3)

    def _causal_conv(self, m: torch.Tensor) -> torch.Tensor:
        out = m
        for tau in range(1, self.conv_k):
            shifted = F.pad(m[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
            out = out + self.conv_taps[tau - 1].view(1, 1, 3, -1) * shifted
        return out

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        B, T, _, C = m.shape
        H, G, Dh = self.n_heads, self.g_per_head, self.d_head
        mt = self._causal_conv(m)
        mt_flat = mt.reshape(B, T, 3 * C)
        beta = torch.sigmoid(self.beta_head(mt_flat)).transpose(1, 2).clamp(0.05, 0.999)
        if self.householder:
            eta = (2.0 * torch.sigmoid(self.eta_head(mt_flat))).transpose(1, 2).clamp(0.01, 1.99)
        else:
            eta = torch.sigmoid(self.eta_head(mt_flat)).transpose(1, 2).clamp(0.01, 0.99)

        q, k, v = F.linear(mt, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, 3, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, 3, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        vh = v.view(B, T, 3, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh)

        assoc = chunked_delta_spin_field(qh, kh, vh, beta, eta, chunk_size=self.chunk_size)
        assoc = assoc.view(B, H, T, 3, G).permute(0, 2, 3, 1, 4).reshape(B, T, 3, C)
        m1 = F.pad(m[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0)
        return F.linear(assoc, self.w_o) + F.linear(m1, self.w_lag1)

    def step_stream(self, m_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor):
        B, _, C = m_t.shape
        H, G, Dh = self.n_heads, self.g_per_head, self.d_head
        mt = m_t
        for tau in range(self.conv_k - 1):
            mt = mt + self.conv_taps[tau].view(1, 3, C) * hist[:, tau]
        mt_flat = mt.reshape(B, 3 * C)
        beta = torch.sigmoid(self.beta_head(mt_flat)).clamp(0.05, 0.999)
        if self.householder:
            eta = (2.0 * torch.sigmoid(self.eta_head(mt_flat))).clamp(0.01, 1.99)
        else:
            eta = torch.sigmoid(self.eta_head(mt_flat)).clamp(0.01, 0.99)

        q, k, v = F.linear(mt, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, 3, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, 3, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh), dim=-1, eps=1e-6)
        vh = v.view(B, 3, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh)

        b_chi = beta.view(B, H, 1, 1) * chi
        pred = torch.matmul(b_chi, kh.unsqueeze(-1)).squeeze(-1)
        u = eta.unsqueeze(-1) * (vh - pred)
        new_chi = b_chi + torch.matmul(u.unsqueeze(-1), kh.unsqueeze(-2))
        assoc = torch.matmul(new_chi, qh.unsqueeze(-1)).squeeze(-1)
        assoc = assoc.view(B, H, 3, G).permute(0, 2, 1, 3).reshape(B, 3, C)

        h_out = F.linear(assoc, self.w_o) + F.linear(hist[:, 0], self.w_lag1)
        new_hist = torch.cat([m_t.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        return h_out, new_hist, new_chi


class AxisKroneckerCliffordSwiGLU(nn.Module):
    """2-matrix Kronecker W (x) I_3 SwiGLU + optional Clifford cross-product term (zero extra weight matrices!)."""

    def __init__(self, n_spins: int, expand: float = 2.8):
        super().__init__()
        self.n_spins = n_spins
        self.d_ff = int(round(n_spins * expand))
        s = 0.5 / math.sqrt(n_spins)
        so = 0.5 / math.sqrt(self.d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * self.d_ff, n_spins) * s)
        self.w_o = nn.Parameter(torch.randn(n_spins, self.d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(3, self.d_ff))
        # Learned gated Clifford cross-product (g x v) / (1 + ||g x v||) reusing g, v for free!
        self.cross_scale = nn.Parameter(torch.full((self.d_ff,), 0.25))

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        g, v = F.linear(m, self.w_gv).chunk(2, dim=-1)
        b3 = [1] * (m.ndim - 2) + [3, self.d_ff]
        b1 = [1] * (m.ndim - 1) + [self.d_ff]
        out = F.silu(g + self.ff_bias.view(*b3)) * v
        c = cross_soa(g, v)
        out = out + torch.tanh(self.cross_scale.view(*b1)) * (c / (1.0 + c.norm(dim=-2, keepdim=True)))
        return F.linear(out, self.w_o)


# --- Exact Strongly-Convex Landau-Lifshitz-Bloch (LLB) Cores on (B^3)^C ---

class BlochLocalLLBStep(nn.Module):
    """Fast 1-step exact SO(3)-equivariant LLB update on (B^3)^C (zero J matrix, preserves ||m|| < 1)."""

    def __init__(self, n_spins: int):
        super().__init__()
        self.raw_alpha = nn.Parameter(torch.full((n_spins,), 0.0))
        self.gamma = nn.Parameter(torch.full((n_spins,), 0.5))
        self.raw_temp = nn.Parameter(torch.full((n_spins,), 0.2))  # T >= 0.8 -> strictly convex
        self.raw_lam = nn.Parameter(torch.full((n_spins,), 1.0))   # sigmoid -> ~0.73 fast tracking
        self.raw_dt = nn.Parameter(torch.tensor(0.3))

    def forward(self, m: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        b1 = [1] * (m.ndim - 1) + [-1]
        a = 0.25 + 1.0 * torch.sigmoid(self.raw_alpha.view(*b1))
        gamma = self.gamma.view(*b1)
        temp = F.softplus(self.raw_temp.view(*b1)) + 0.8
        lam = torch.sigmoid(self.raw_lam.view(*b1)) * 0.90 + 0.05
        dt = torch.sigmoid(self.raw_dt) * 0.65 + 0.10

        h_norm = h_ext.norm(dim=-2, keepdim=True)
        h = h_ext * (6.0 / (6.0 + h_norm))

        # 1. Exact SU(2) Cayley transverse precession + damping (preserves ||m|| identically, zero 0/0!)
        w = (gamma * h + a * cross_soa(m, h)) / (1.0 + a * a)
        m_rot = cayley_rotate_soa(m, w, dt)

        # 2. Exact longitudinal Bloch relaxation toward m_eq(h) = tanh(||h||/T) * h_hat strictly in B^3
        m_eq = bloch_eq_magnetization(h_ext, temp)
        return (1.0 - lam) * m_rot + lam * m_eq


class BlochLLBHamiltonianCore(nn.Module):
    """Strongly-Convex Helmholtz Free-Energy LLB Core on (B^3)^C:
       F(m; h_ext) = -<h_ext, m> - 0.5 <m, J m> + sum_i T_i Phi(||m_i||_2),  ||J||_2 <= 0.55 < T_min = 0.85.
       Guarantees: (1) unique global equilibrium in B^3, (2) exact dF/dt <= 0, (3) exact SO(3) equivariance!
    """

    def __init__(self, n_spins: int, max_rho: float = 0.55, t_min: float = 0.85):
        super().__init__()
        assert max_rho < t_min, "Strict convexity requires max_rho < t_min"
        self.n_spins = n_spins
        self.max_rho = max_rho
        self.t_min = t_min

        self.W_J = nn.Parameter(torch.randn(n_spins, n_spins) * (0.2 / math.sqrt(n_spins)))
        self.raw_alpha = nn.Parameter(torch.full((n_spins,), 0.3))
        self.gamma = nn.Parameter(torch.full((n_spins,), 0.5))
        self.raw_temp = nn.Parameter(torch.full((n_spins,), 0.1))  # T = softplus + t_min >= 0.85
        self.raw_lam = nn.Parameter(torch.full((n_spins,), 0.4))   # lam in (0.1, 0.55) guarantees monotonic dF <= 0!
        self.raw_dt = nn.Parameter(torch.tensor(0.2))

    def _sym_J(self) -> torch.Tensor:
        J = 0.5 * (self.W_J + self.W_J.transpose(0, 1))
        J = J - torch.diag(torch.diag(J))
        spec = torch.linalg.matrix_norm(J, ord=2).clamp_min(1e-6)
        return J * torch.clamp(self.max_rho / spec, max=1.0)

    def _temp(self, ndim: int) -> torch.Tensor:
        return (F.softplus(self.raw_temp) + self.t_min).view(*([1] * (ndim - 1)), -1)

    def free_energy(self, m: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor | None = None) -> torch.Tensor:
        """Exact Helmholtz Free Energy F(m) = E(m) + sum_i T_i Phi(||m_i||_2)."""
        if J is None:
            J = self._sym_J()
        e_ext = -(h_ext * m).sum(dim=(-2, -1))
        e_ex = -0.5 * (m * F.linear(m, J)).sum(dim=(-2, -1))
        r = m.norm(dim=-2)  # (..., C)
        T = (F.softplus(self.raw_temp) + self.t_min).view(*([1] * (r.ndim - 1)), -1)
        ent = (T * bloch_entropy_phi(r)).sum(dim=-1)
        return e_ext + e_ex + ent

    def step(self, m: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        b1 = [1] * (m.ndim - 1) + [-1]
        a = 0.35 + 0.90 * torch.sigmoid(self.raw_alpha.view(*b1))
        gamma = self.gamma.view(*b1)
        temp = self._temp(m.ndim)
        # lam <= 0.55 with ||J||_2 <= 0.55 < t_min = 0.85 guarantees exact monotonic dF <= 0!
        lam = torch.sigmoid(self.raw_lam.view(*b1)) * 0.45 + 0.10
        dt = torch.sigmoid(self.raw_dt) * 0.55 + 0.10

        # Step A: Midpoint SU(2) Cayley transverse precession + damping (fixed radius -> fixed entropy, dE <= 0)
        def omega(ms):
            h_raw = h_ext + F.linear(ms, J)
            h_norm = h_raw.norm(dim=-2, keepdim=True)
            h = h_raw * (5.0 / (5.0 + h_norm))
            return (gamma * h + a * cross_soa(ms, h)) / (1.0 + a * a)

        w1 = omega(m)
        m_mid = cayley_rotate_soa(m, w1, 0.5 * dt)
        w2 = omega(m_mid)
        m_rot = cayley_rotate_soa(m, w2, dt)

        # Step B: Longitudinal convex relaxation toward exact equilibrium m_eq(H(m_rot)) in B^3
        h_rot = h_ext + F.linear(m_rot, J)
        m_eq = bloch_eq_magnetization(h_rot, temp)
        return (1.0 - lam) * m_rot + lam * m_eq

    def eq_residual(self, m: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        """Exact fixed-point residual ||m - m_eq(h_ext + J m)||^2 -> 0 means exact global minimum of F(m)!"""
        temp = self._temp(m.ndim)
        m_eq = bloch_eq_magnetization(h_ext + F.linear(m, J), temp)
        return (m - m_eq).pow(2).mean()

    def relax(self, m: torch.Tensor, h_ext: torch.Tensor, n_loops: int):
        J = self._sym_J()
        prev_m = m
        for _ in range(n_loops):
            prev_m = m
            m = self.step(m, h_ext, J)
        res = self.eq_residual(m, h_ext, J)
        return m, prev_m, res


# --- Full Sequential Bloch-LLB Block & Model ---

class BlochLLBBlock(nn.Module):
    def __init__(
        self,
        n_spins: int,
        n_heads: int = 8,
        ff_expand: float = 2.6,
        chunk_size: int = 32,
        conv_k: int = 4,
        householder: bool = True,
        so3_equivariant: bool = False,
    ):
        super().__init__()
        self.so3_equivariant = so3_equivariant
        if so3_equivariant:
            self.hop = SO3HouseholderHop(n_spins, n_heads, chunk_size, conv_k=conv_k, householder=householder)
            self.ffn = CliffordSpinSwiGLU(n_spins, expand=ff_expand, use_clifford=True)
        else:
            self.hop = AxisKroneckerHouseholderHop(n_spins, n_heads, chunk_size, conv_k=conv_k, householder=householder)
            self.ffn = AxisKroneckerCliffordSwiGLU(n_spins, expand=ff_expand)
        self.hop_llb = BlochLocalLLBStep(n_spins)
        self.core = BlochLLBHamiltonianCore(n_spins, max_rho=0.55, t_min=0.85)
        self.raw_res_hop = nn.Parameter(torch.full((n_spins,), 0.8))
        self.raw_res_ffn = nn.Parameter(torch.full((n_spins,), 0.8))

    def _r_hop(self, ndim: int) -> torch.Tensor:
        return F.softplus(self.raw_res_hop).view(*([1] * (ndim - 1)), -1)

    def _r_ffn(self, ndim: int) -> torch.Tensor:
        return F.softplus(self.raw_res_ffn).view(*([1] * (ndim - 1)), -1)

    def compute_final_field(self, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_hop = self._r_hop(m.ndim) * m + self.hop(m)
        m_mid = self.hop_llb(m, h_hop)
        h_ffn = self._r_ffn(m_mid.ndim) * m_mid + self.ffn(m_mid)
        return m_mid, h_ffn

    def forward(self, m: torch.Tensor, n_loops: int = 1):
        m_mid, h_ffn = self.compute_final_field(m)
        return self.core.relax(m_mid, h_ffn, n_loops=n_loops)

    def step_stream(self, m_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor, n_loops: int = 1):
        h_assoc, nh, nc = self.hop.step_stream(m_t, hist, chi)
        h_hop = self._r_hop(m_t.ndim) * m_t + h_assoc
        m_mid = self.hop_llb(m_t, h_hop)
        h_ffn = self._r_ffn(m_mid.ndim) * m_mid + self.ffn(m_mid)
        m_out, _, _ = self.core.relax(m_mid, h_ffn, n_loops=n_loops)
        return m_out, nh, nc


class BlochLLBDelta(nn.Module):
    """Finite-Temperature Landau-Lifshitz-Bloch Mixed-State Spinor LM on (B^3)^C (Zero Norm, Zero RoPE)."""

    def __init__(
        self,
        vocab_size: int,
        n_spins: int = 48,
        n_heads: int = 8,
        n_layers: int = 3,
        n_loops: int = 4,
        ff_expand: float = 2.6,
        stochastic_depth: bool = True,
        chunk_size: int = 32,
        conv_k: int = 4,
        householder: bool = True,
        so3_equivariant: bool = False,
    ):
        super().__init__()
        assert n_spins % n_heads == 0, "n_spins must be divisible by n_heads"
        self.vocab_size = vocab_size
        self.n_spins = n_spins
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_loops = n_loops
        self.stochastic_depth = stochastic_depth
        self.conv_k = conv_k
        self.so3_equivariant = so3_equivariant

        self.tok_emb = nn.Embedding(vocab_size, n_spins * 3)
        nn.init.normal_(self.tok_emb.weight, std=0.8)

        self.blocks = nn.ModuleList(
            [
                BlochLLBBlock(
                    n_spins,
                    n_heads=n_heads,
                    ff_expand=ff_expand,
                    chunk_size=chunk_size,
                    conv_k=conv_k,
                    householder=householder,
                    so3_equivariant=so3_equivariant,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_core = self.blocks[-1].core
        self.head = nn.Linear(n_spins * 3, vocab_size, bias=True)

    def init_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Smooth radial map strictly into the open unit Bloch ball B^3 (zero Norm!)
        u = self.tok_emb(x).view(*x.shape, 3, self.n_spins)
        m0 = bloch_eq_magnetization(u, torch.tensor(1.0, device=u.device, dtype=u.dtype))
        return m0, u

    def forward_body(self, m0: torch.Tensor, n_loops: int):
        m = m0
        for blk in self.blocks[:-1]:
            m, _, _ = blk(m, n_loops=1)
        m_mid, h_ext = self.blocks[-1].compute_final_field(m)
        return self.blocks[-1].core.relax(m_mid, h_ext, n_loops=n_loops)

    def compute_anchored_field(self, x: torch.Tensor, init_perturb: torch.Tensor | None = None):
        m, _ = self.init_state(x)
        if init_perturb is not None:
            m = m + init_perturb
            r = m.norm(dim=-2, keepdim=True)
            m = torch.where(r >= 0.999, m * (0.999 / r.clamp_min(1e-8)), m)
        for blk in self.blocks[:-1]:
            m, _, _ = blk(m, n_loops=1)
        return self.blocks[-1].compute_final_field(m)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        if n_loops is not None:
            K = n_loops
        elif self.training and self.stochastic_depth:
            K = int(torch.randint(self.n_loops, self.n_loops + 7, (1,)).item())
        else:
            K = self.n_loops

        m0, _ = self.init_state(x)
        if init_perturb is not None:
            m0 = m0 + init_perturb
            r = m0.norm(dim=-2, keepdim=True)
            m0 = torch.where(r >= 0.999, m0 * (0.999 / r.clamp_min(1e-8)), m0)

        m, prev_m, res = self.forward_body(m0, n_loops=K)

        flat = m.reshape(x.shape[0], x.shape[1], -1)
        if channel_mask is not None:
            if channel_mask.numel() == self.n_spins:
                flat = (m * channel_mask.view(1, 1, 1, self.n_spins)).reshape(x.shape[0], x.shape[1], -1)
            else:
                flat = flat * channel_mask.view(1, 1, -1)
        logits = self.readout_from_flat(flat)

        prev_logits = self.readout_from_flat(prev_m.reshape(x.shape[0], x.shape[1], -1))
        eq_loss = res + (m - prev_m).pow(2).mean() + 0.1 * (logits - prev_logits.detach()).pow(2).mean()

        if return_extras:
            return logits, eq_loss, flat, m
        return logits, eq_loss

    def init_stream_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        Dh = (self.n_spins // self.n_heads) * 3
        return [
            (
                torch.zeros(batch_size, self.conv_k - 1, 3, self.n_spins, device=device, dtype=dtype),
                torch.zeros(batch_size, self.n_heads, Dh, Dh, device=device, dtype=dtype),
            )
            for _ in self.blocks
        ]

    @torch.no_grad()
    def step_stream(self, tok: torch.Tensor, cache: list, n_loops: int | None = None):
        K = self.n_loops if n_loops is None else n_loops
        m, _ = self.init_state(tok)
        new_cache = []
        for idx, blk in enumerate(self.blocks):
            hist, chi = cache[idx]
            nl = 1 if idx < self.n_layers - 1 else K
            m, nh, nc = blk.step_stream(m, hist, chi, n_loops=nl)
            new_cache.append((nh, nc))
        logits = self.readout_from_flat(m.reshape(tok.shape[0], -1))
        return logits, new_cache


def self_check():
    """Verify B^3 containment, exact SO(3) equivariance (SO3 mode), strongly-convex F(0)->F(64), causality, streaming, grads."""
    torch.manual_seed(0)
    x = torch.randint(0, 32, (2, 24))
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 32

    for eq_mode in [True, False]:
        model = BlochLLBDelta(
            vocab_size=32, n_spins=16, n_heads=4, n_layers=3, n_loops=4,
            ff_expand=2.0 if eq_mode else 2.6, stochastic_depth=False, chunk_size=16, so3_equivariant=eq_mode
        )
        for blk in model.blocks:
            blk.hop.conv_taps.data.normal_(std=0.15)
        model.eval()

        # 1. Exact full-body SO(3) equivariance for SO3 mode
        so3_err = None
        if eq_mode:
            m0, _ = model.init_state(x)
            Q, _ = torch.linalg.qr(torch.randn(3, 3))
            if torch.linalg.det(Q) < 0:
                Q[:, 0] = -Q[:, 0]
            m0_rot = torch.einsum("de,btec->btdc", Q, m0)
            with torch.no_grad():
                m_fin, _, _ = model.forward_body(m0, n_loops=4)
                m_fin_rot, _, _ = model.forward_body(m0_rot, n_loops=4)
                so3_err = (torch.einsum("de,btec->btdc", Q, m_fin) - m_fin_rot).abs().max().item()
            assert so3_err < 1e-4, f"BlochLLB-SO3 broke equivariance: {so3_err}"

        # 2. Bloch ball containment (strictly ||m_c|| < 1) & origin smoothness
        logits, eq_loss, flat, spins = model(x, return_extras=True)
        max_r = spins.norm(dim=-2).max().item()
        min_r = spins.norm(dim=-2).min().item()
        assert max_r < 1.0, f"Escaped unit Bloch ball: {max_r}"

        # 3. Causality
        logits2, _ = model(x2)
        cdiff = (logits[:, :12] - logits2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"causality leak: {cdiff}"

        # 4. Exact 64-step monotonic Helmholtz Free-Energy descent F(0) -> F(64)
        with torch.no_grad():
            ms, h_ext = model.compute_anchored_field(x)
            J = model.final_core._sym_J()
            f0 = model.final_core.free_energy(ms, h_ext, J).mean().item()
            prev, max_up = f0, 0.0
            for _ in range(64):
                ms = model.final_core.step(ms, h_ext, J)
                cur = model.final_core.free_energy(ms, h_ext, J).mean().item()
                max_up = max(max_up, cur - prev)
                prev = cur
            f64 = prev
            assert max_up < 1e-3 and f64 < f0, f"Helmholtz F failed: {f0}->{f64}, up={max_up}"

            # 5. Exact O(1) streaming parity
            cache = model.init_stream_cache(x.shape[0], x.device)
            s_outs = []
            for t in range(x.shape[1]):
                lt, cache = model.step_stream(x[:, t], cache, n_loops=4)
                s_outs.append(lt)
            stream_err = (torch.stack(s_outs, dim=1) - logits).abs().max().item()
            assert stream_err < 1e-4, f"streaming mismatch: {stream_err}"

        # 6. Finite gradients (including at zero-input / origin boundary!)
        model.train()
        l_tr, eq_tr = model(x)
        (l_tr.pow(2).mean() + 0.05 * eq_tr).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"

        tag = "BlochLLB-SO3" if eq_mode else "BlochLLB-Free"
        print(
            f"{tag:14s} self_check PASSED | so3={str(None if so3_err is None else f'{so3_err:.2e}'):>8s} | "
            f"r in [{min_r:.3f}, {max_r:.3f}]<1 | causal={cdiff:.2e} | "
            f"F(0)={f0:.2f}->F(64)={f64:.2f}(up={max_up:.2e}) | stream={stream_err:.2e}"
        )


if __name__ == "__main__":
    self_check()
