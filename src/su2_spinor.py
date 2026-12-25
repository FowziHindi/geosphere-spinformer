"""SU2-Hamilton-Spinor-Delta (SU2SpinorV4): Exact Right-SU(2)-Equivariant Quaternion Spinor Architecture on (S^3)^C.

First-principles Lie-group upgrade over S^2 CliffordSpinDelta (v3) solving its 3 structural ceilings:
  1. 50% more manifold DOF per spinor: states live on S^3 ~= SU(2) subset R^4 (3 DOF/spinor instead of 2 on S^2),
     with exact unit-norm bound ||q_c||_2 == 1 -> S_act <= sqrt(4) = 2.00 (zero LayerNorm, zero RoPE).
  2. Full 4-channel Right-SU(2)-Equivariant Hamilton SwiGLU (SU2HamiltonSwiGLU):
       p = a (x) conj(b)   [ALL 4 components (dot, cross_x, cross_y, cross_z) are EXACTLY right-SU(2)-invariant!]
       h = W_o (SiLU(M_4 p + bias) (x) b)   [EXACTLY right-SU(2)-equivariant, uses ONLY 2 matrices W_a, W_b!]
     Recovers the 31% narrower FFN & 4x fewer nonlinear gates that held S^2 CliffordSpinSwiGLU back vs Euclidean!
  3. Exact SU(2)-LLG Hamiltonian Dynamics on (S^3)^C:
       E(q; h) = -<h, q>_4 - 0.5 <q, J q>_4   (J = J^T, ||J||_2 <= 0.55)
       (s, tau) = H (x) conj(q)   ->   omega = (alpha * tau + tau x g) / (1 + alpha^2)
       q_new = ((1, 0.5*dt*omega) / sqrt(1 + ||0.5*dt*omega||^2)) (x) q
     Exact energy dissipation dE/dt = -0.5 * sum_i (alpha_i/(1+alpha_i^2)) ||tau_i||^2 <= 0 with
     energy-conserving gyroscopic precession (tau x g) perp tau, and exact full-body right-SU(2) equivariance!
  4. Householder negative-eigenvalue unit-spinor Delta-Rule (eta in (0, 2), ||I - eta k k^T||_2 == 1)
     in SoA layout (..., 4, C) with exact O(1)-memory step_stream() matching parallel forward().
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deltaspin import chunked_delta_spin_field


# --- Exact Hamilton Quaternion Primitives in SoA Layout (..., 4, C) ---

def qconj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (w, -x, -y, -z) for SoA tensor (..., 4, C)."""
    w, x, y, z = q.unbind(dim=-2)
    return torch.stack([w, -x, -y, -z], dim=-2)


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton quaternion product a (x) b for SoA tensors (..., 4, C)."""
    aw, ax, ay, az = a.unbind(dim=-2)
    bw, bx, by, bz = b.unbind(dim=-2)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-2,
    )


def qmul_conj_right(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute a (x) conj(b): strictly invariant under right SU(2) action (a, b) -> (a R, b R)."""
    aw, ax, ay, az = a.unbind(dim=-2)
    bw, bx, by, bz = b.unbind(dim=-2)
    # conj(b) = (bw, -bx, -by, -bz)
    return torch.stack(
        [
            aw * bw + ax * bx + ay * by + az * bz,
            -aw * bx + ax * bw - ay * bz + az * by,
            -aw * by + ax * bz + ay * bw - az * bx,
            -aw * bz - ax * by + ay * bx + az * bw,
        ],
        dim=-2,
    )


def cross3_soa(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """3D cross product on SoA vector tensors (..., 3, C)."""
    ax, ay, az = a.unbind(dim=-2)
    bx, by, bz = b.unbind(dim=-2)
    return torch.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dim=-2)


def cayley_su2_left(q: torch.Tensor, omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Exact S^3-preserving SU(2) left-Cayley rotation: q_new = ((1, v)/sqrt(1+|v|^2)) (x) q.

    Args:
        q:     (..., 4, C) unit quaternion spinors on S^3
        omega: (..., 3, C) Lie-algebra su(2) angular velocity
        dt:    scalar or broadcastable step size
    """
    v = 0.5 * dt * omega  # (..., 3, C)
    vx, vy, vz = v.unbind(dim=-2)
    inv_n = torch.rsqrt(1.0 + vx * vx + vy * vy + vz * vz)
    rw, rx, ry, rz = inv_n, vx * inv_n, vy * inv_n, vz * inv_n
    qw, qx, qy, qz = q.unbind(dim=-2)
    return torch.stack(
        [
            rw * qw - rx * qx - ry * qy - rz * qz,
            rw * qx + rx * qw + ry * qz - rz * qy,
            rw * qy - rx * qz + ry * qw + rz * qx,
            rw * qz + rx * qy - ry * qx + rz * qw,
        ],
        dim=-2,
    )


# --- Right-SU(2)-Equivariant Householder Associative Spinor Hop ---

class SU2HouseholderHop(nn.Module):
    """Right-SU(2)-equivariant residual k=4 spinor-conv + Householder (eta in (0,2)) Delta-Rule."""

    def __init__(
        self,
        n_spinors: int,
        n_heads: int = 8,
        chunk_size: int = 32,
        conv_k: int = 4,
        householder: bool = True,
    ):
        super().__init__()
        assert n_spinors % n_heads == 0, "n_spinors must be divisible by n_heads"
        self.n_spinors = n_spinors
        self.n_heads = n_heads
        self.g_per_head = n_spinors // n_heads
        self.d_head = self.g_per_head * 4
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.householder = householder

        # Scalar per-spinor causal taps (c_0 = 1.0 residual) -> strictly right-SU(2)-equivariant
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, n_spinors))

        s = 0.5 / math.sqrt(n_spinors)
        self.w_qkv = nn.Parameter(torch.randn(3 * n_spinors, n_spinors) * s)
        self.w_o = nn.Parameter(torch.randn(n_spinors, n_spinors) * s)
        self.w_lag1 = nn.Parameter(torch.randn(n_spinors, n_spinors) * (0.25 / math.sqrt(n_spinors)))

        # Full 4-component right-SU(2)-invariant descriptor Q (x) conj(K) + <q, q_tilde>_4 -> 5C invariants
        self.beta_head = nn.Linear(5 * n_spinors, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))

        self.eta_head = nn.Linear(5 * n_spinors, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7 if householder else -0.3)

    def _causal_conv(self, q: torch.Tensor) -> torch.Tensor:
        out = q
        for tau in range(1, self.conv_k):
            shifted = F.pad(q[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
            out = out + self.conv_taps[tau - 1].view(1, 1, 1, -1) * shifted
        return out

    def _gates(self, Q: torch.Tensor, K: torch.Tensor, q: torch.Tensor, qt: torch.Tensor):
        # All 5*C features are EXACT right-SU(2) invariants!
        qk_inv = qmul_conj_right(Q, K)                 # (..., 4, C)
        dot_qt = (q * qt).sum(dim=-2, keepdim=True)    # (..., 1, C)
        inv = torch.cat([qk_inv, dot_qt], dim=-2).flatten(start_dim=-2)  # (..., 5*C)
        beta = torch.sigmoid(self.beta_head(inv)).clamp(0.05, 0.999)
        if self.householder:
            eta = (2.0 * torch.sigmoid(self.eta_head(inv))).clamp(0.01, 1.99)
        else:
            eta = torch.sigmoid(self.eta_head(inv)).clamp(0.01, 0.99)
        return beta, eta

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        # q: (B, T, 4, C)
        B, T, _, C = q.shape
        H, G, Dh = self.n_heads, self.g_per_head, self.d_head
        qt = self._causal_conv(q)

        Q, K, V = F.linear(qt, self.w_qkv).chunk(3, dim=-1)
        beta, eta = self._gates(Q, K, q, qt)
        beta = beta.transpose(1, 2)
        eta = eta.transpose(1, 2)

        Qh = F.normalize(Q.view(B, T, 4, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        Kh = F.normalize(K.view(B, T, 4, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        Vh = V.view(B, T, 4, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh)

        assoc = chunked_delta_spin_field(Qh, Kh, Vh, beta, eta, chunk_size=self.chunk_size)
        assoc = assoc.view(B, H, T, 4, G).permute(0, 2, 3, 1, 4).reshape(B, T, 4, C)
        q1 = F.pad(q[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0)
        return F.linear(assoc, self.w_o) + F.linear(q1, self.w_lag1)

    def step_stream(self, q_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor):
        B, _, C = q_t.shape
        H, G, Dh = self.n_heads, self.g_per_head, self.d_head
        qt = q_t
        for tau in range(self.conv_k - 1):
            qt = qt + self.conv_taps[tau].view(1, 1, C) * hist[:, tau]

        Q, K, V = F.linear(qt, self.w_qkv).chunk(3, dim=-1)
        beta, eta = self._gates(Q, K, q_t, qt)

        Qh = F.normalize(Q.view(B, 4, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh), dim=-1, eps=1e-6)
        Kh = F.normalize(K.view(B, 4, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh), dim=-1, eps=1e-6)
        Vh = V.view(B, 4, H, G).permute(0, 2, 1, 3).reshape(B, H, Dh)

        b_chi = beta.view(B, H, 1, 1) * chi
        pred = torch.matmul(b_chi, Kh.unsqueeze(-1)).squeeze(-1)
        u = eta.unsqueeze(-1) * (Vh - pred)
        new_chi = b_chi + torch.matmul(u.unsqueeze(-1), Kh.unsqueeze(-2))
        assoc = torch.matmul(new_chi, Qh.unsqueeze(-1)).squeeze(-1)
        assoc = assoc.view(B, H, 4, G).permute(0, 2, 1, 3).reshape(B, 4, C)

        h_out = F.linear(assoc, self.w_o) + F.linear(hist[:, 0], self.w_lag1)
        new_hist = torch.cat([q_t.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        return h_out, new_hist, new_chi


# --- Full 4-Channel Right-SU(2)-Equivariant Hamilton SwiGLU (ONLY 2 Matrices W_a, W_b!) ---

class SU2HamiltonSwiGLU(nn.Module):
    """Exact Right-SU(2)-Equivariant 4-Channel Quaternion SwiGLU:
         p = a (x) conj(b)             [exact right-SU(2) invariant, 4 channels!]
         g = SiLU(M_4 p + bias)        [4x richer nonlinear gating than S^2 scalar dot!]
         out = W_o (g (x) b_bounded)   [exact right-SU(2) equivariant!]
    """

    def __init__(self, n_spinors: int, expand: float = 3.0):
        super().__init__()
        self.n_spinors = n_spinors
        self.d_ff = int(round(n_spinors * expand))

        s = 0.5 / math.sqrt(n_spinors)
        so = 0.5 / math.sqrt(self.d_ff)
        # ONLY 2 input projections (same budget as Euclidean SwiGLU!)
        self.w_ab = nn.Parameter(torch.randn(2 * self.d_ff, n_spinors) * s)
        self.w_o = nn.Parameter(torch.randn(n_spinors, self.d_ff) * so)
        # Tiny 4x4 quaternion-invariant channel mixer (16 params!) initialized near identity
        self.q_mix = nn.Parameter(torch.eye(4) + 0.05 * torch.randn(4, 4))
        self.gate_bias = nn.Parameter(torch.zeros(4, self.d_ff))

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        # q: (..., 4, C)
        a, b = F.linear(q, self.w_ab).chunk(2, dim=-1)  # each (..., 4, d_ff)
        p = qmul_conj_right(a, b)                       # (..., 4, d_ff), EXACT right-SU(2) invariant!
        # Mix the 4 invariant components (scalar dot + 3 cross-product axes) via 4x4 matrix
        p_mix = torch.einsum("de,...ec->...dc", self.q_mix, p)
        b_shape = [1] * (q.ndim - 2) + [4, self.d_ff]
        g = F.silu(p_mix + self.gate_bias.view(*b_shape))
        # Smooth norm bound on b prevents quartic spikes under 4-bit quantization (strictly equivariant!)
        b_norm = b.norm(dim=-2, keepdim=True)
        b_safe = b / (1.0 + 0.25 * b_norm)
        return F.linear(qmul(g, b_safe), self.w_o)


# --- Exact SU(2)-LLG Hamiltonian Cores on (S^3)^C (dE/dt <= 0, Gyroscopic Precession, Right-SU(2) Equivariant) ---

class SU2LocalLLGStep(nn.Module):
    """Fast 1-step exact right-SU(2)-equivariant LLG on (S^3)^C (zero J matrix)."""

    def __init__(self, n_spinors: int, n_steps: int = 1, field_bound: float = 4.0):
        super().__init__()
        self.n_steps = n_steps
        self.field_bound = field_bound
        self.raw_a0 = nn.Parameter(torch.full((n_spinors,), 0.3))
        self.raw_a1 = nn.Parameter(torch.full((n_spinors,), 1.0))
        self.prec_g = nn.Parameter(torch.randn(3, n_spinors) * 0.4)
        self.raw_dt = nn.Parameter(torch.tensor(0.8))

    def forward(self, q: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        b1 = [1] * (q.ndim - 1) + [-1]
        b3 = [1] * (q.ndim - 2) + [3, -1]
        a0 = self.raw_a0.view(*b1)
        a1 = self.raw_a1.view(*b1)
        g = self.prec_g.view(*b3)
        dt = torch.sigmoid(self.raw_dt) * 1.2 + 0.25

        h_norm = h_ext.norm(dim=-2, keepdim=True)
        h = h_ext * (self.field_bound / (self.field_bound + h_norm))

        for _ in range(self.n_steps):
            def omega(qs):
                prod = qmul_conj_right(h, qs)  # (..., 4, C), exact right-SU(2) invariant!
                align = prod[..., 0:1, :] / (h.norm(dim=-2, keepdim=True).clamp_min(1e-6))
                tau = prod[..., 1:4, :]        # exact su(2) geodesic torque
                a = 0.35 + 1.05 * torch.sigmoid(a0 + a1 * align)
                # Conservative gyroscopic precession (tau x g) is identically orthogonal to tau!
                return (a * tau + cross3_soa(tau, g)) / (1.0 + a * a)

            w1 = omega(q)
            q_mid = cayley_su2_left(q, w1, 0.5 * dt)
            w2 = omega(q_mid)
            q = cayley_su2_left(q, w2, dt)
        return q


class SU2HamiltonianCore(nn.Module):
    """Exact Right-SU(2)-Equivariant Symmetric Heisenberg SU(2)-LLG Core on (S^3)^C (dE/dt <= 0)."""

    def __init__(self, n_spinors: int, max_rho: float = 0.55, max_dt: float = 1.0, field_bound: float = 4.0):
        super().__init__()
        self.n_spinors = n_spinors
        self.max_rho = max_rho
        self.max_dt = max_dt
        self.field_bound = field_bound

        self.W_J = nn.Parameter(torch.randn(n_spinors, n_spinors) * (0.2 / math.sqrt(n_spinors)))
        self.raw_a0 = nn.Parameter(torch.full((n_spinors,), 0.3))
        self.raw_a1 = nn.Parameter(torch.full((n_spinors,), 1.2))
        self.prec_g = nn.Parameter(torch.randn(3, n_spinors) * 0.4)
        self.raw_dt = nn.Parameter(torch.tensor(0.5))

    def _sym_J(self) -> torch.Tensor:
        J = 0.5 * (self.W_J + self.W_J.transpose(0, 1))
        J = J - torch.diag(torch.diag(J))
        spec = torch.linalg.matrix_norm(J, ord=2).clamp_min(1e-6)
        return J * torch.clamp(self.max_rho / spec, max=1.0)

    def energy(self, q: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor | None = None) -> torch.Tensor:
        if J is None:
            J = self._sym_J()
        e_ext = -(h_ext * q).sum(dim=(-2, -1))
        Jq = F.linear(q, J)
        e_ex = -0.5 * (q * Jq).sum(dim=(-2, -1))
        return e_ext + e_ex

    def _neg_grad_E(self, q: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        return h_ext + F.linear(q, J)

    def step(self, q: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        b1 = [1] * (q.ndim - 1) + [-1]
        b3 = [1] * (q.ndim - 2) + [3, -1]
        a0 = self.raw_a0.view(*b1)
        a1 = self.raw_a1.view(*b1)
        g = self.prec_g.view(*b3)
        dt = torch.sigmoid(self.raw_dt) * self.max_dt + 0.20

        def eff_omega(qs):
            h_raw = self._neg_grad_E(qs, h_ext, J)
            h_norm = h_raw.norm(dim=-2, keepdim=True)
            h = h_raw * (self.field_bound / (self.field_bound + h_norm))
            prod = qmul_conj_right(h, qs)
            align = prod[..., 0:1, :] / (h.norm(dim=-2, keepdim=True).clamp_min(1e-6))
            tau = prod[..., 1:4, :]
            a = 0.35 + 1.05 * torch.sigmoid(a0 + a1 * align)
            return (a * tau + cross3_soa(tau, g)) / (1.0 + a * a)

        w1 = eff_omega(q)
        q_mid = cayley_su2_left(q, w1, 0.5 * dt)
        w2 = eff_omega(q_mid)
        return cayley_su2_left(q, w2, dt)

    def torque_residual(self, q: torch.Tensor, h_ext: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        h_hat = F.normalize(self._neg_grad_E(q, h_ext, J), dim=-2, eps=1e-6)
        tau = qmul_conj_right(h_hat, q)[..., 1:4, :]
        return tau.pow(2).mean()

    def relax(self, q: torch.Tensor, h_ext: torch.Tensor, n_loops: int):
        J = self._sym_J()
        prev_q = q
        for _ in range(n_loops):
            prev_q = q
            q = self.step(q, h_ext, J)
        torque = self.torque_residual(q, h_ext, J)
        return q, prev_q, torque


# --- Full Sequential SU2SpinorBlock & SU2SpinorDelta Model ---

class SU2SpinorBlock(nn.Module):
    """Sequential SU2HouseholderHop -> SU2LocalLLG -> SU2HamiltonSwiGLU -> SU2HamiltonianCore."""

    def __init__(
        self,
        n_spinors: int,
        n_heads: int = 8,
        ff_expand: float = 3.0,
        chunk_size: int = 32,
        conv_k: int = 4,
        householder: bool = True,
    ):
        super().__init__()
        self.hop = SU2HouseholderHop(n_spinors, n_heads, chunk_size, conv_k=conv_k, householder=householder)
        self.hop_llg = SU2LocalLLGStep(n_spinors, n_steps=1)
        self.ffn = SU2HamiltonSwiGLU(n_spinors, expand=ff_expand)
        self.core = SU2HamiltonianCore(n_spinors, max_rho=0.55, max_dt=1.0)
        self.raw_res_hop = nn.Parameter(torch.full((n_spinors,), 0.55))
        self.raw_res_ffn = nn.Parameter(torch.full((n_spinors,), 0.55))

    def _r_hop(self, ndim: int) -> torch.Tensor:
        return F.softplus(self.raw_res_hop).view(*([1] * (ndim - 1)), -1)

    def _r_ffn(self, ndim: int) -> torch.Tensor:
        return F.softplus(self.raw_res_ffn).view(*([1] * (ndim - 1)), -1)

    def compute_final_field(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_hop = self._r_hop(q.ndim) * q + self.hop(q)
        q_mid = self.hop_llg(q, h_hop)
        h_ffn = self._r_ffn(q_mid.ndim) * q_mid + self.ffn(q_mid)
        return q_mid, h_ffn

    def forward(self, q: torch.Tensor, n_loops: int = 1):
        q_mid, h_ffn = self.compute_final_field(q)
        return self.core.relax(q_mid, h_ffn, n_loops=n_loops)

    def step_stream(self, q_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor, n_loops: int = 1):
        h_assoc, nh, nc = self.hop.step_stream(q_t, hist, chi)
        h_hop = self._r_hop(q_t.ndim) * q_t + h_assoc
        q_mid = self.hop_llg(q_t, h_hop)
        h_ffn = self._r_ffn(q_mid.ndim) * q_mid + self.ffn(q_mid)
        q_out, _, _ = self.core.relax(q_mid, h_ffn, n_loops=n_loops)
        return q_out, nh, nc


class SU2SpinorDelta(nn.Module):
    """SU2SpinorV4: Exact Right-SU(2)-Equivariant Quaternion Spinor Architecture on (S^3)^C."""

    def __init__(
        self,
        vocab_size: int,
        n_spinors: int = 36,
        n_heads: int = 6,
        n_layers: int = 4,
        n_loops: int = 4,
        ff_expand: float = 3.0,
        stochastic_depth: bool = True,
        chunk_size: int = 32,
        conv_k: int = 4,
        householder: bool = True,
    ):
        super().__init__()
        assert n_spinors % n_heads == 0, "n_spinors must be divisible by n_heads"
        self.vocab_size = vocab_size
        self.n_spinors = n_spinors
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_loops = n_loops
        self.stochastic_depth = stochastic_depth
        self.conv_k = conv_k

        self.tok_emb = nn.Embedding(vocab_size, n_spinors * 4)
        nn.init.normal_(self.tok_emb.weight, std=1.0)

        self.blocks = nn.ModuleList(
            [
                SU2SpinorBlock(
                    n_spinors,
                    n_heads=n_heads,
                    ff_expand=ff_expand,
                    chunk_size=chunk_size,
                    conv_k=conv_k,
                    householder=householder,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_core = self.blocks[-1].core
        self.head = nn.Linear(n_spinors * 4, vocab_size, bias=True)

    def init_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.tok_emb(x).view(*x.shape, 4, self.n_spinors)
        q0 = F.normalize(u, dim=-2, eps=1e-6)
        return q0, u

    def forward_body(self, q0: torch.Tensor, n_loops: int):
        """Strictly Right-SU(2)-Equivariant deep body from q0 in (S^3)^C to final equilibrium q_L."""
        q = q0
        for blk in self.blocks[:-1]:
            q, _, _ = blk(q, n_loops=1)
        q_mid, h_ext = self.blocks[-1].compute_final_field(q)
        return self.blocks[-1].core.relax(q_mid, h_ext, n_loops=n_loops)

    def compute_anchored_field(self, x: torch.Tensor, init_perturb: torch.Tensor | None = None):
        q, _ = self.init_state(x)
        if init_perturb is not None:
            q = F.normalize(q + init_perturb, dim=-2, eps=1e-6)
        for blk in self.blocks[:-1]:
            q, _, _ = blk(q, n_loops=1)
        return self.blocks[-1].compute_final_field(q)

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

        q0, _ = self.init_state(x)
        if init_perturb is not None:
            q0 = F.normalize(q0 + init_perturb, dim=-2, eps=1e-6)

        q, prev_q, torque = self.forward_body(q0, n_loops=K)

        flat = q.reshape(x.shape[0], x.shape[1], -1)
        if channel_mask is not None:
            if channel_mask.numel() == self.n_spinors:
                flat = (q * channel_mask.view(1, 1, 1, self.n_spinors)).reshape(x.shape[0], x.shape[1], -1)
            else:
                flat = flat * channel_mask.view(1, 1, -1)
        logits = self.readout_from_flat(flat)

        prev_logits = self.readout_from_flat(prev_q.reshape(x.shape[0], x.shape[1], -1))
        eq_loss = torque + (q - prev_q).pow(2).mean() + 0.1 * (logits - prev_logits.detach()).pow(2).mean()

        if return_extras:
            return logits, eq_loss, flat, q
        return logits, eq_loss

    def init_stream_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        Dh = (self.n_spinors // self.n_heads) * 4
        return [
            (
                torch.zeros(batch_size, self.conv_k - 1, 4, self.n_spinors, device=device, dtype=dtype),
                torch.zeros(batch_size, self.n_heads, Dh, Dh, device=device, dtype=dtype),
            )
            for _ in self.blocks
        ]

    @torch.no_grad()
    def step_stream(self, tok: torch.Tensor, cache: list, n_loops: int | None = None):
        K = self.n_loops if n_loops is None else n_loops
        q, _ = self.init_state(tok)
        new_cache = []
        for idx, blk in enumerate(self.blocks):
            hist, chi = cache[idx]
            nl = 1 if idx < self.n_layers - 1 else K
            q, nh, nc = blk.step_stream(q, hist, chi, n_loops=nl)
            new_cache.append((nh, nc))
        logits = self.readout_from_flat(q.reshape(tok.shape[0], -1))
        return logits, new_cache


def self_check():
    """Verify full-body right-SU(2) equivariance, S^3 unit norm, causality, 64-step dE/dt<=0, streaming, grads."""
    torch.manual_seed(0)
    model = SU2SpinorDelta(
        vocab_size=32, n_spinors=16, n_heads=4, n_layers=3, n_loops=4, ff_expand=2.5, stochastic_depth=False, chunk_size=16
    )
    for blk in model.blocks:
        blk.hop.conv_taps.data.normal_(std=0.15)
    model.eval()

    x = torch.randint(0, 32, (2, 24))
    q0, _ = model.init_state(x)

    # Random unit quaternion R in SU(2) = S^3 acting on the RIGHT across all spinors
    R = F.normalize(torch.randn(1, 1, 4, 1), dim=-2).expand_as(q0)
    q0_rot = qmul(q0, R)

    with torch.no_grad():
        q_fin, _, _ = model.forward_body(q0, n_loops=4)
        q_fin_rot, _, _ = model.forward_body(q0_rot, n_loops=4)
        su2_err = (qmul(q_fin, R) - q_fin_rot).abs().max().item()
    assert su2_err < 1e-4, f"Full-body Right-SU(2) equivariance broken: {su2_err}"

    logits, eq_loss, flat, spinors = model(x, return_extras=True)
    norm_err = (spinors.norm(dim=-2) - 1.0).abs().max().item()
    assert norm_err < 1e-5, f"S^3 norm drift: {norm_err}"

    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 32
    logits2, _ = model(x2)
    cdiff = (logits[:, :12] - logits2[:, :12]).abs().max().item()
    assert cdiff < 1e-5, f"causality leak: {cdiff}"

    with torch.no_grad():
        qs, h_ext = model.compute_anchored_field(x)
        J = model.final_core._sym_J()
        e0 = model.final_core.energy(qs, h_ext, J).mean().item()
        prev, max_up = e0, 0.0
        for _ in range(64):
            qs = model.final_core.step(qs, h_ext, J)
            cur = model.final_core.energy(qs, h_ext, J).mean().item()
            max_up = max(max_up, cur - prev)
            prev = cur
        e64 = prev
        assert max_up < 1e-3 and e64 < e0, f"SU(2) energy failed: {e0}->{e64}, up={max_up}"

        cache = model.init_stream_cache(x.shape[0], x.device)
        s_outs = []
        for t in range(x.shape[1]):
            lt, cache = model.step_stream(x[:, t], cache, n_loops=4)
            s_outs.append(lt)
        stream_err = (torch.stack(s_outs, dim=1) - logits).abs().max().item()
        assert stream_err < 1e-4, f"streaming mismatch: {stream_err}"

    model.train()
    l_tr, eq_tr = model(x)
    (l_tr.pow(2).mean() + 0.05 * eq_tr).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on SU2SpinorDelta.{name}"

    print(
        f"su2_spinor.self_check PASSED | full_body_su2={su2_err:.2e} | S3_norm={norm_err:.2e} | "
        f"causal={cdiff:.2e} | E(0)={e0:.2f}->E(64)={e64:.2f}(up={max_up:.2e}) | stream={stream_err:.2e}"
    )


if __name__ == "__main__":
    self_check()
