"""Phase 3 Pillar 3A: Loxo-Cayley (Non-Abelian Rank-2 SO(d_r) Cayley Rotation + Complex Loxodromic Phase).

Breaks the non-solvable 60-state alternating group A_5 wall via two exact geometric primitives:
  1. Exact O(d_r) Rank-2 Cayley rotation in SO(d_r) from skew-symmetric generator a b^T - b a^T:
       R_cayley = (I + a b^T - b a^T)(I - a b^T + b a^T)^{-1} = I + 2 U M^{-1} U^T
     with det(M) = 1 + ||a||^2 ||b||^2 - (a.b)^2 >= 1 identically (zero singularities, det(R) == +1).
  2. Content-gated complex loxodromic phase beta_t * exp(i * omega_t(x_t)) acting on paired 2D planes
     (giving exact 180-degree rotations at finite omega = pi with zero Cayley infinity blowup).
  3. Exact O(log T) parallel associative prefix scan over left-acting SO(d_r) state matrices
     S_t = A_t S_{t-1} + (1 - beta_t) B_t (pure orthogonal group product when beta_t -> 1).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from geospin import geodesic_sphere_residual
from so3_v2 import quantize_q4_0_ls


def ste_q4_0_ls(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Straight-through estimator for Gauss-Markov sub-block-32 Q4_0-LS 4-bit weights."""
    q = quantize_q4_0_ls(w.detach(), block_size=block_size)
    return w + (q - w).detach()


def rank2_cayley_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact rank-2 Cayley rotation R = (I + Omega)(I - Omega)^{-1} in SO(d) for Omega = a b^T - b a^T.

    Args:
        a, b: (..., d) generator vectors.
    Returns:
        R: (..., d, d) exact special orthogonal matrix (R^T R == I, det(R) == +1).
    """
    d = a.shape[-1]
    a2 = (a * a).sum(dim=-1)          # (...)
    b2 = (b * b).sum(dim=-1)          # (...)
    ab = (a * b).sum(dim=-1)          # (...)
    det_m = 1.0 + (a2 * b2 - ab * ab).clamp_min(0.0)  # strictly >= 1.0 by Cauchy-Schwarz!
    inv_det = 2.0 / det_m

    # U M^{-1} U^T = inv_det/2 * (-b2 * a a^T + (1+ab) * a b^T - (1-ab) * b a^T - a2 * b b^T)
    c_aa = -b2 * inv_det
    c_ab = (1.0 + ab) * inv_det
    c_ba = -(1.0 - ab) * inv_det
    c_bb = -a2 * inv_det

    eye = torch.eye(d, device=a.device, dtype=a.dtype).view(*([1] * (a.ndim - 1)), d, d)
    aa = a.unsqueeze(-1) * a.unsqueeze(-2)
    ab_m = a.unsqueeze(-1) * b.unsqueeze(-2)
    ba_m = b.unsqueeze(-1) * a.unsqueeze(-2)
    bb = b.unsqueeze(-1) * b.unsqueeze(-2)
    return (
        eye
        + c_aa.unsqueeze(-1).unsqueeze(-1) * aa
        + c_ab.unsqueeze(-1).unsqueeze(-1) * ab_m
        + c_ba.unsqueeze(-1).unsqueeze(-1) * ba_m
        + c_bb.unsqueeze(-1).unsqueeze(-1) * bb
    )


def loxodromic_phase_matrix(omega: torch.Tensor, d: int) -> torch.Tensor:
    """Block-diagonal 2D complex rotation exp(i * omega) in SO(d) (last dim fixed if d is odd).

    Args:
        omega: (..., d // 2) phase angles.
    Returns:
        R_phase: (..., d, d) exact SO(d) phase rotation matrix.
    """
    n_pairs = d // 2
    cos_w = torch.cos(omega)
    sin_w = torch.sin(omega)
    R = torch.zeros(*omega.shape[:-1], d, d, device=omega.device, dtype=omega.dtype)
    for p in range(n_pairs):
        i0, i1 = 2 * p, 2 * p + 1
        R[..., i0, i0] = cos_w[..., p]
        R[..., i0, i1] = -sin_w[..., p]
        R[..., i1, i0] = sin_w[..., p]
        R[..., i1, i1] = cos_w[..., p]
    if d % 2 == 1:
        R[..., d - 1, d - 1] = 1.0
    return R


def associative_scan_mat_affine(A: torch.Tensor, B: torch.Tensor, S0: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) parallel Hillis-Steele associative scan for S_t = A_t @ S_{t-1} + B_t.

    Args:
        A:  (..., T, d, d) transition matrices
        B:  (..., T, d, d) additive injections
        S0: (..., 1, d, d) initial matrix state (e.g., identity I_d)
    Returns:
        S:  (..., T, d, d) strictly causal states S_0, S_1, ..., S_{T-1}
    """
    T = A.shape[-3]
    if T == 0:
        return A.new_empty(*A.shape)
    # Composition of affine maps (A2, B2) o (A1, B1) = (A2 @ A1, A2 @ B1 + B2)
    cur_A = A
    cur_B = B
    step = 1
    while step < T:
        A_prev = cur_A[..., :-step, :, :]
        B_prev = cur_B[..., :-step, :, :]
        A_curr = cur_A[..., step:, :, :]
        B_curr = cur_B[..., step:, :, :]
        new_A = torch.matmul(A_curr, A_prev)
        new_B = torch.matmul(A_curr, B_prev) + B_curr
        cur_A = torch.cat([cur_A[..., :step, :, :], new_A], dim=-3)
        cur_B = torch.cat([cur_B[..., :step, :, :], new_B], dim=-3)
        step <<= 1
    return torch.matmul(cur_A, S0) + cur_B


class LoxoCayleyBlock(nn.Module):
    """Left-acting SO(d_r) Rank-2 Cayley + Complex Loxodromic Phase block on unit-RMS hyperspheres."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_rot: int = 4,
        d_sphere: int = 16,
        ff_expand: float = 1.8,
        conv_k: int = 2,
    ):
        super().__init__()
        assert d_model % d_sphere == 0 and d_sphere >= 2
        assert d_rot >= 3, "d_rot >= 3 required for non-abelian SO(3) / A_5"
        self.D = d_model
        self.H = n_heads
        self.d_rot = d_rot
        self.n_pairs = d_rot // 2
        self.d_sphere = d_sphere
        self.n_spheres = d_model // d_sphere
        self.rms_scale = math.sqrt(d_sphere)
        self.conv_k = conv_k

        # Short causal conv for optional bigram conditioning
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model)) if conv_k > 1 else None

        # Predict per-head Cayley generators (a, b in R^{d_rot}), loxodromic phases omega, decay beta, injection B
        self.ab_proj = nn.Linear(d_model, n_heads * 2 * d_rot, bias=True)
        self.omega_proj = nn.Linear(d_model, n_heads * self.n_pairs, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_proj.weight)
        # Initialize beta close to 1.0 (exact unitary SO(d_rot) group regime ready from step 0!)
        self.beta_proj.bias.data.copy_(torch.linspace(3.5, 6.0, n_heads))

        # Optional damped injection matrix when beta < 1 (vanishes cleanly when beta -> 1)
        self.inj_proj = nn.Linear(d_model, n_heads * d_rot * d_rot, bias=False)
        nn.init.normal_(self.inj_proj.weight, std=0.1 / math.sqrt(d_model))

        # Project full H * d_rot * d_rot orthogonal matrix states back to D
        self.out_proj = nn.Linear(n_heads * d_rot * d_rot, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.5 / math.sqrt(n_heads * d_rot * d_rot))

        # SwiGLU FFN on unit-RMS spheres
        d_ff = int(round(d_model * ff_expand))
        self.w_gv = nn.Linear(d_model, 2 * d_ff, bias=True)
        self.w_ff_o = nn.Linear(d_ff, d_model, bias=False)
        self.raw_eta_hop = nn.Parameter(torch.full((self.n_spheres,), 0.8))
        self.raw_eta_ffn = nn.Parameter(torch.full((self.n_spheres,), 0.8))

    def _geo_step(self, m: torch.Tensor, u: torch.Tensor, raw_eta: torch.Tensor) -> torch.Tensor:
        orig = m.shape
        ms = m.reshape(*orig[:-1], self.n_spheres, self.d_sphere)
        us = u.reshape(*orig[:-1], self.n_spheres, self.d_sphere)
        eta = F.softplus(raw_eta).view(*([1] * (ms.ndim - 2)), self.n_spheres, 1)
        return geodesic_sphere_residual(ms, us, eta).reshape(orig)

    def _make_AB(self, x_in: torch.Tensor):
        # x_in: (..., D)
        lead = x_in.shape[:-1]
        H, dr = self.H, self.d_rot
        ab = self.ab_proj(x_in).view(*lead, H, 2, dr)
        a, b = ab[..., 0, :], ab[..., 1, :]
        omega = math.pi * torch.tanh(self.omega_proj(x_in).view(*lead, H, self.n_pairs))
        beta = torch.sigmoid(self.beta_proj(x_in)).view(*lead, H, 1, 1)  # in (0, 1], NO artificial <0.999 cap!

        R_cay = rank2_cayley_matrix(a, b)          # (..., H, dr, dr)
        R_lox = loxodromic_phase_matrix(omega, dr) # (..., H, dr, dr)
        R_tot = torch.matmul(R_lox, R_cay)         # exact SO(dr)!
        A = beta * R_tot
        inj = self.inj_proj(x_in).view(*lead, H, dr, dr)
        B_mat = (1.0 - beta) * inj
        return A, B_mat

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        # m: (B, T, D) living on (S^{d_s-1})^M
        B, T, D = m.shape
        x_in = m * self.rms_scale
        if self.conv_taps is not None and T > 1:
            mt = x_in
            for tau in range(1, self.conv_k):
                mt = mt + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(x_in[:, :-tau], (0, 0, tau, 0), value=0.0)
        else:
            mt = x_in

        with torch.amp.autocast(device_type=m.device.type, enabled=False):
            A, B_mat = self._make_AB(mt.float())  # (B, T, H, dr, dr)
            A_h = A.permute(0, 2, 1, 3, 4)        # (B, H, T, dr, dr)
            B_h = B_mat.permute(0, 2, 1, 3, 4)
            S0 = torch.eye(self.d_rot, device=m.device, dtype=torch.float32).view(1, 1, 1, self.d_rot, self.d_rot).expand(B, self.H, 1, -1, -1)
            S = associative_scan_mat_affine(A_h, B_h, S0)  # (B, H, T, dr, dr)
            S_flat = S.permute(0, 2, 1, 3, 4).reshape(B, T, self.H * self.d_rot * self.d_rot).to(m.dtype)

        u1 = self.out_proj(S_flat)
        m = self._geo_step(m, u1 / self.rms_scale, self.raw_eta_hop)
        g, val = self.w_gv(m * self.rms_scale).chunk(2, dim=-1)
        u2 = self.w_ff_o(F.silu(g) * val)
        return self._geo_step(m, u2 / self.rms_scale, self.raw_eta_ffn)

    @torch.no_grad()
    def step_stream(self, m_t: torch.Tensor, hist: torch.Tensor | None, S_prev: torch.Tensor):
        B, D = m_t.shape
        x_in = m_t * self.rms_scale
        if self.conv_taps is not None and hist is not None:
            mt = x_in
            for tau in range(self.conv_k - 1):
                mt = mt + self.conv_taps[tau].view(1, D) * (hist[:, tau] * self.rms_scale)
            new_hist = torch.cat([m_t.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        else:
            mt = x_in
            new_hist = hist

        A, B_mat = self._make_AB(mt.float())  # (B, H, dr, dr)
        S_new = torch.matmul(A, S_prev) + B_mat
        u1 = self.out_proj(S_new.reshape(B, self.H * self.d_rot * self.d_rot).to(m_t.dtype))
        m = self._geo_step(m_t, u1 / self.rms_scale, self.raw_eta_hop)
        g, val = self.w_gv(m * self.rms_scale).chunk(2, dim=-1)
        u2 = self.w_ff_o(F.silu(g) * val)
        return self._geo_step(m, u2 / self.rms_scale, self.raw_eta_ffn), new_hist, S_new


class LoxoCayleyNet(nn.Module):
    """Zero-Norm, Zero-RoPE Non-Abelian SO(d_r) Rank-2 Cayley + Loxodromic Phase sequence model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 6,
        d_rot: int = 4,
        d_sphere: int = 16,
        n_layers: int = 2,
        ff_expand: float = 1.5,
        conv_k: int = 1,
    ):
        super().__init__()
        assert d_model % d_sphere == 0
        self.vocab_size, self.D, self.H, self.d_rot = vocab_size, d_model, n_heads, d_rot
        self.d_sphere, self.n_spheres, self.n_layers, self.conv_k = d_sphere, d_model // d_sphere, n_layers, conv_k
        self.rms_scale = math.sqrt(d_sphere)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=1.0)
        self.blocks = nn.ModuleList(
            [LoxoCayleyBlock(d_model, n_heads, d_rot, d_sphere, ff_expand, conv_k) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def init_state(self, x: torch.Tensor) -> torch.Tensor:
        u = self.tok_emb(x).view(*x.shape, self.n_spheres, self.d_sphere)
        return F.normalize(u, dim=-1, eps=1e-6).view(*x.shape, self.D)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        m = self.init_state(x)
        for blk in self.blocks:
            m = blk(m)
        flat = m * self.rms_scale
        logits = self.readout_from_flat(flat)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, flat, m) if return_extras else (logits, zero)

    def init_stream_cache(self, batch_size: int, device: torch.device):
        eye = torch.eye(self.d_rot, device=device, dtype=torch.float32).view(1, 1, self.d_rot, self.d_rot).expand(batch_size, self.H, -1, -1).clone()
        return [
            (
                torch.zeros(batch_size, self.conv_k - 1, self.D, device=device) if self.conv_k > 1 else None,
                eye.clone(),
            )
            for _ in self.blocks
        ]

    @torch.no_grad()
    def step_stream(self, tok: torch.Tensor, cache: list):
        m = self.init_state(tok)
        new_cache = []
        for idx, blk in enumerate(self.blocks):
            hist, S = cache[idx]
            m, nh, nS = blk.step_stream(m, hist, S)
            new_cache.append((nh, nS))
        return self.readout_from_flat(m * self.rms_scale), new_cache


class UnitaryLoxoCayleyNet(nn.Module):
    """Exact Unitary (beta=1) Product-of-Rank-2 Cayley + Loxodromic Phase SO(d_rot) Group Tracker.

    Eliminates the two failure modes discovered on 60-state non-solvable A_5:
      1. Short-horizon decay cheat: locking beta=1 prevents gradient descent from collapsing S_t
         into a bigram table (t=0,1) before non-abelian group grokking occurs.
      2. Rank-4 generator span: composing R_loxo(omega) @ Cayley(a1, b1) @ Cayley(a2, b2) spans
         all 5-cycles (rank-4 skew) and 180-deg double transpositions (finite omega=pi) in SO(5).
    """

    def __init__(self, vocab_size: int, n_heads: int = 4, d_rot: int = 5, d_hid: int = 160, mode: str = "rank2x2_loxo", qat_q4: bool = False):
        super().__init__()
        assert mode in ("rank2x2_loxo", "rank2_loxo", "full_skew")
        self.vocab_size, self.H, self.d_rot, self.mode = vocab_size, n_heads, d_rot, mode
        self.qat_q4 = qat_q4
        if mode == "full_skew":
            self.skew_emb = nn.Embedding(vocab_size, n_heads * d_rot * d_rot)
            nn.init.normal_(self.skew_emb.weight, std=1.0)
        elif mode == "rank2x2_loxo":
            self.ab_emb = nn.Embedding(vocab_size, n_heads * 4 * d_rot)
            nn.init.normal_(self.ab_emb.weight, std=1.0)
            self.om_emb = nn.Embedding(vocab_size, n_heads * (d_rot // 2))
            nn.init.normal_(self.om_emb.weight, std=1.5)
        else:
            self.ab_emb = nn.Embedding(vocab_size, n_heads * 2 * d_rot)
            nn.init.normal_(self.ab_emb.weight, std=1.0)
            self.om_emb = nn.Embedding(vocab_size, n_heads * (d_rot // 2))
            nn.init.normal_(self.om_emb.weight, std=1.5)
        s_dim = n_heads * d_rot * d_rot
        self.lin = nn.Linear(s_dim, vocab_size)
        self.w_gv = nn.Linear(s_dim, 2 * d_hid)
        self.head = nn.Linear(d_hid, vocab_size)

    def _q(self, w: torch.Tensor) -> torch.Tensor:
        return ste_q4_0_ls(w, block_size=32) if self.qat_q4 else w

    def _rotation_matrix(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape
        H, dr = self.H, self.d_rot
        if self.mode == "full_skew":
            M = F.embedding(x, self._q(self.skew_emb.weight)).view(*lead, H, dr, dr)
            Om = 0.5 * (M - M.transpose(-1, -2))
            eye = torch.eye(dr, device=x.device, dtype=M.dtype).view(*([1] * (len(lead) + 1)), dr, dr)
            return torch.linalg.solve(eye - Om, eye + Om)
        om = math.pi * torch.tanh(F.embedding(x, self._q(self.om_emb.weight)).view(*lead, H, dr // 2))
        R_lox = loxodromic_phase_matrix(om, dr)
        if self.mode == "rank2x2_loxo":
            ab = F.embedding(x, self._q(self.ab_emb.weight)).view(*lead, H, 4, dr)
            R1 = rank2_cayley_matrix(ab[..., 0, :], ab[..., 1, :])
            R2 = rank2_cayley_matrix(ab[..., 2, :], ab[..., 3, :])
            return torch.matmul(R_lox, torch.matmul(R1, R2))
        ab = F.embedding(x, self._q(self.ab_emb.weight)).view(*lead, H, 2, dr)
        return torch.matmul(R_lox, rank2_cayley_matrix(ab[..., 0, :], ab[..., 1, :]))

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        g, v = F.linear(flat, self._q(self.w_gv.weight), self.w_gv.bias).chunk(2, dim=-1)
        return F.linear(flat, self._q(self.lin.weight), self.lin.bias) + F.linear(
            F.silu(g) * v, self._q(self.head.weight), self.head.bias
        )

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        B, T = x.shape
        H, dr = self.H, self.d_rot
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            R = self._rotation_matrix(x).float()  # (B, T, H, dr, dr)
            A = R.permute(0, 2, 1, 3, 4)          # (B, H, T, dr, dr)
            S0 = torch.eye(dr, device=x.device, dtype=torch.float32).view(1, 1, 1, dr, dr).expand(B, H, 1, -1, -1)
            S = associative_scan_mat_affine(A, torch.zeros_like(A), S0)
            S_flat = S.permute(0, 2, 1, 3, 4).reshape(B, T, H * dr * dr)
        logits = self.readout_from_flat(S_flat)
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, S_flat, S) if return_extras else (logits, zero)

    def init_stream_cache(self, batch_size: int, device: torch.device):
        return torch.eye(self.d_rot, device=device, dtype=torch.float32).view(1, 1, self.d_rot, self.d_rot).expand(batch_size, self.H, -1, -1).clone()

    @torch.no_grad()
    def step_stream(self, tok: torch.Tensor, S_prev: torch.Tensor):
        R = self._rotation_matrix(tok).float()  # (B, H, dr, dr)
        S_new = torch.matmul(R, S_prev)
        return self.readout_from_flat(S_new.reshape(tok.shape[0], -1)), S_new


def self_check():
    """Verify exact SO(d_r) orthogonality, det=+1, scan vs sequential ground truth, causality, streaming, grads."""
    torch.manual_seed(0)
    for d in (3, 4, 6):
        a = torch.randn(4, 8, d) * 2.5
        b = torch.randn(4, 8, d) * 2.5
        # Verify exact algebraic SO(d) identity in float64 (<1e-12) and float32 (<5e-5)
        R64 = rank2_cayley_matrix(a.double(), b.double())
        eye64 = torch.eye(d, dtype=torch.float64).expand_as(R64)
        o64 = (torch.matmul(R64.transpose(-1, -2), R64) - eye64).abs().max().item()
        d64 = (torch.linalg.det(R64) - 1.0).abs().max().item()
        assert o64 < 1e-12 and d64 < 1e-12, f"SO({d}) fp64 failed: {o64}, {d64}"

        R = rank2_cayley_matrix(a, b)
        eye = torch.eye(d).expand_as(R)
        orth_err = (torch.matmul(R.transpose(-1, -2), R) - eye).abs().max().item()
        det_err = (torch.linalg.det(R) - 1.0).abs().max().item()
        # Verify exact Cayley equation (I - Omega) R == (I + Omega)
        Omega = a.unsqueeze(-1) * b.unsqueeze(-2) - b.unsqueeze(-1) * a.unsqueeze(-2)
        cay_err = (torch.matmul(eye - Omega, R) - (eye + Omega)).abs().max().item()
        assert orth_err < 5e-5 and det_err < 5e-5 and cay_err < 5e-5, f"SO({d}) failed: {orth_err}, {det_err}, {cay_err}"

    # Verify associative_scan_mat_affine matches sequential loop on odd T=29
    B, H, T, d = 2, 3, 29, 4
    A = rank2_cayley_matrix(torch.randn(B, H, T, d), torch.randn(B, H, T, d)) * 0.95
    Bm = torch.randn(B, H, T, d, d) * 0.1
    S0 = torch.eye(d).view(1, 1, 1, d, d).expand(B, H, 1, d, d)
    S_par = associative_scan_mat_affine(A, Bm, S0)
    cur = S0.squeeze(2)
    seq = []
    for t in range(T):
        cur = torch.matmul(A[:, :, t], cur) + Bm[:, :, t]
        seq.append(cur)
    S_seq = torch.stack(seq, dim=2)
    scan_err = (S_par - S_seq).abs().max().item()
    assert scan_err < 1e-5, f"Scan mismatch: {scan_err}"

    # Full model causality, streaming parity, sphere norm, finite grads
    m = LoxoCayleyNet(vocab_size=60, d_model=64, n_heads=4, d_rot=4, d_sphere=16, n_layers=2, ff_expand=1.5, conv_k=2)
    m.blocks[0].conv_taps.data.normal_(std=0.1)
    m.eval()
    x = torch.randint(0, 60, (2, 24))
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 60
    with torch.no_grad():
        l1, _, flat1, ms = m(x, return_extras=True)
        l2, _ = m(x2)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        norm_err = (ms.view(2, 24, 4, 16).norm(dim=-1) - 1.0).abs().max().item()
        assert cdiff < 1e-5 and norm_err < 1e-5
        cache = m.init_stream_cache(2, x.device)
        s_outs = []
        for t in range(24):
            lt, cache = m.step_stream(x[:, t], cache)
            s_outs.append(lt)
        stream_err = (torch.stack(s_outs, dim=1) - l1).abs().max().item()
        assert stream_err < 1e-4, f"Stream mismatch: {stream_err}"

    m.train()
    m(x)[0].pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on LoxoCayley.{nm}"

    # Verify UnitaryLoxoCayleyNet (SO(5) rank2x2_loxo): exact SO(5) state, causality, streaming, grads
    um = UnitaryLoxoCayleyNet(vocab_size=60, n_heads=4, d_rot=5, d_hid=64, mode="rank2x2_loxo")
    um.eval()
    with torch.no_grad():
        ul1, _, _, uS = um(x, return_extras=True)
        ul2, _ = um(x2)
        ucdiff = (ul1[:, :12] - ul2[:, :12]).abs().max().item()
        uorth = (torch.matmul(uS.transpose(-1, -2), uS) - torch.eye(5)).abs().max().item()
        assert ucdiff < 1e-5 and uorth < 1e-4, f"UnitaryLoxo failed: causal={ucdiff}, orth={uorth}"
        ucache = um.init_stream_cache(2, x.device)
        us_outs = []
        for t in range(24):
            ult, ucache = um.step_stream(x[:, t], ucache)
            us_outs.append(ult)
        ustream = (torch.stack(us_outs, dim=1) - ul1).abs().max().item()
        assert ustream < 1e-4, f"UnitaryLoxo stream mismatch: {ustream}"
    um.train()
    um(x)[0].pow(2).mean().backward()
    for nm, p in um.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on UnitaryLoxo.{nm}"

    print(
        f"loxo_cayley.self_check PASSED | orth={orth_err:.2e} | det_err={det_err:.2e} | "
        f"cay_err={cay_err:.2e} | scan={scan_err:.2e} | causal={cdiff:.2e} | stream={stream_err:.2e} | "
        f"unitary_so5_orth={uorth:.2e} | unitary_stream={ustream:.2e}"
    )


if __name__ == "__main__":
    self_check()
