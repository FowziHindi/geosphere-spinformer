"""Phase 5 Pillar 5.1: Unified Cartan-DeltaNet (Rank-r Householder Reflections + Learned chi0).

By the Cartan-Dieudonne theorem, composing r=2 Householder reflections per step:
  A_t = beta_t * (I - eta_{t,2} k_{t,2} k_{t,2}^T) (I - eta_{t,1} k_{t,1} k_{t,1}^T)
spans exact proper SO(D_h) rotations (det = +1, including exact 180-deg rotations when k_1 perp k_2)
and doubles associative write bandwidth inside the exact same H * D_h * D_h recurrent state.

All rank-r transitions reuse the exact fused SRAM-tiled Triton WY kernel via r-way substep interleaving
(with beta = 1.0 on substeps 0..r-2 and q = 0 on substeps 0..r-2).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deltaspin import chunked_delta_spin_field
from loxo_cayley import associative_scan_mat_affine, ste_q4_0_ls
from models import RMSNorm


def cartan_rankr_delta_field(
    q: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    beta: torch.Tensor,
    etas: torch.Tensor,
    chi0: torch.Tensor | None = None,
    chunk_size: int = 32,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Exact O(T) rank-r Cartan-Dieudonne Householder Delta-Rule via substep interleaving.

    Args:
        q:    (B, H, T, Dh) query vectors (read strictly after all r substeps at token t).
        ks:   (B, H, T, r, Dh) unit-norm reflection keys (||ks[..., j, :]||_2 == 1).
        vs:   (B, H, T, r, Dv) value vectors.
        beta: (B, H, T) decay in (0, 1] applied once per token (at substep r-1).
        etas: (B, H, T, r) write rates in (0, 2].
        chi0: Optional initial state (B, H, Dv, Dh) or (H, Dv, Dh).
        chunk_size: Token-space chunk size (substep chunk is min(64, r * chunk_size)).
    Returns:
        o:    (B, H, T, Dv) strictly causal readout chi_t @ q_t.
    """
    B, H, T, r, Dk = ks.shape
    Dv = vs.shape[-1]
    if T == 0:
        return vs.new_empty(B, H, 0, Dv)
    if r == 1:
        return chunked_delta_spin_field(
            q, ks[:, :, :, 0], vs[:, :, :, 0], beta, etas[:, :, :, 0],
            chunk_size=chunk_size, chi0=chi0, use_triton=use_triton,
        )

    # Interleave r substeps per token:
    # - substeps 0..r-2 carry beta=1.0 and q=0
    # - substep r-1 carries token beta and token q (reads chi_t after all r reflections!)
    q_int = torch.zeros((B, H, T, r, Dk), device=q.device, dtype=q.dtype)
    q_int[:, :, :, r - 1] = q
    beta_int = torch.ones((B, H, T, r), device=beta.device, dtype=beta.dtype)
    beta_int[:, :, :, r - 1] = beta

    sub_L = 64 if (r * chunk_size >= 64) else 32
    o_int = chunked_delta_spin_field(
        q_int.reshape(B, H, T * r, Dk),
        ks.reshape(B, H, T * r, Dk),
        vs.reshape(B, H, T * r, Dv),
        beta_int.reshape(B, H, T * r),
        etas.reshape(B, H, T * r),
        chunk_size=sub_L,
        chi0=chi0,
        use_triton=use_triton,
    )
    return o_int.view(B, H, T, r, Dv)[:, :, :, r - 1]


class CartanUnitaryTracker(nn.Module):
    """Exact Unitary (beta=1, eta=2, v=0, chi0=I) Cartan-Dieudonne SO(d_rot) Group Tracker.

    Each token x maps to r unit reflection keys k_{x, 0..r-1} in S^{d_rot - 1} (normalized AFTER
    optional Q4_0-LS STE quantization so every H_j = I - 2 k_j k_j^T stays exact orthogonal even in 4-bit!).
    For even r (e.g. r=2, r=4), det(H_1 ... H_r) = (-1)^r = +1 identically -> exact SO(d_rot)!
    """

    def __init__(
        self,
        vocab_size: int,
        n_heads: int = 4,
        d_rot: int = 5,
        r_reflections: int = 2,
        d_hid: int = 160,
        qat_q4: bool = False,
        near_id_eps: float | None = None,
    ):
        super().__init__()
        assert r_reflections >= 2 and r_reflections % 2 == 0, "Even r required for det=+1 in SO(d_rot)"
        self.vocab_size = vocab_size
        self.H = n_heads
        self.d_rot = d_rot
        self.r = r_reflections
        self.qat_q4 = qat_q4
        self.near_id_eps = near_id_eps

        if near_id_eps is not None:
            n_pairs = r_reflections // 2
            self.a_emb = nn.Embedding(vocab_size, n_heads * n_pairs * d_rot)
            self.delta_emb = nn.Embedding(vocab_size, n_heads * n_pairs * d_rot)
            nn.init.normal_(self.a_emb.weight, std=1.0)
            nn.init.normal_(self.delta_emb.weight, std=near_id_eps)
            self.k_emb = None
        else:
            self.k_emb = nn.Embedding(vocab_size, n_heads * r_reflections * d_rot)
            nn.init.normal_(self.k_emb.weight, std=1.0)
            self.a_emb = None
            self.delta_emb = None

        s_dim = n_heads * d_rot * d_rot
        self.lin = nn.Linear(s_dim, vocab_size)
        self.w_gv = nn.Linear(s_dim, 2 * d_hid)
        self.head = nn.Linear(d_hid, vocab_size)

    def _q(self, w: torch.Tensor) -> torch.Tensor:
        return ste_q4_0_ls(w, block_size=32) if self.qat_q4 else w

    def _unit_keys(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize AFTER STE quantization so quantized reflections stay exact orthogonal (||k||_2 == 1)!
        if self.near_id_eps is not None:
            n_pairs = self.r // 2
            a = F.embedding(x, self._q(self.a_emb.weight)).view(*x.shape, self.H, n_pairs, self.d_rot)
            d = F.embedding(x, self._q(self.delta_emb.weight)).view(*x.shape, self.H, n_pairs, self.d_rot)
            k1 = F.normalize(a.float(), dim=-1, eps=1e-6)
            k2 = F.normalize((a + d).float(), dim=-1, eps=1e-6)
            return torch.stack([k1, k2], dim=-2).reshape(*x.shape, self.H, self.r, self.d_rot)
        k_raw = F.embedding(x, self._q(self.k_emb.weight)).view(*x.shape, self.H, self.r, self.d_rot)
        return F.normalize(k_raw.float(), dim=-1, eps=1e-6)

    def _step_matrices(self, x: torch.Tensor) -> torch.Tensor:
        """Compute exact SO(d_rot) transition M_t = H_r ... H_1 (left action S_t = M_t S_{t-1})."""
        ks = self._unit_keys(x)  # (..., H, r, d_rot)
        d = self.d_rot
        eye = torch.eye(d, device=x.device, dtype=torch.float32).view(*([1] * (ks.ndim - 2)), d, d)
        M = eye.expand(*ks.shape[:-2], d, d).contiguous()
        for j in range(self.r):
            kj = ks[..., j, :]
            Hj = eye - 2.0 * kj.unsqueeze(-1) * kj.unsqueeze(-2)
            M = torch.matmul(Hj, M)
        return M

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        g, v = F.linear(flat, self._q(self.w_gv.weight), self.w_gv.bias).chunk(2, dim=-1)
        return F.linear(flat, self._q(self.lin.weight), self.lin.bias) + F.linear(
            F.silu(g) * v, self._q(self.head.weight), self.head.bias
        )

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        B, T = x.shape
        H, dr = self.H, self.d_rot
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            M = self._step_matrices(x)  # (B, T, H, dr, dr)
            A = M.permute(0, 2, 1, 3, 4)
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
        M = self._step_matrices(tok)  # (B, H, dr, dr)
        S_new = torch.matmul(M, S_prev)
        return self.readout_from_flat(S_new.reshape(tok.shape[0], -1)), S_new


class CartanDeltaBlock(nn.Module):
    """Unified Cartan-DeltaNet block: Pre-RMSNorm + resConv + w_lag1 + r-reflection Householder + chi0 + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        r_reflections: int = 2,
        ff_expand: float = 1.60,
        chunk_size: int = 32,
        conv_k: int = 4,
        use_lag1: bool = True,
        use_chi0: bool = True,
        init_chi0_scale: float = 0.05,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert r_reflections >= 1
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.r = r_reflections
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.use_lag1 = use_lag1
        self.use_chi0 = use_chi0

        self.n1 = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        # Project q (1), k (r), v (r) in a single fused GEMM: (1 + 2*r) * D
        self.w_qkv = nn.Parameter(torch.randn((1 + 2 * r_reflections) * d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))

        self.eta_head = nn.Linear(d_model, n_heads * r_reflections, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        if use_chi0:
            eye = torch.eye(self.Dh).unsqueeze(0).repeat(n_heads, 1, 1) * init_chi0_scale
            self.chi0 = nn.Parameter(eye)
        else:
            self.register_parameter("chi0", None)

        self.n2 = RMSNorm(d_model)
        d_ff = int(round(d_model * ff_expand))
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh, r = self.H, self.Dh, self.r
        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)

        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        etas = (2.0 * torch.sigmoid(self.eta_head(ht))).view(B, T, H, r).permute(0, 2, 1, 3).clamp(0.01, 2.0)

        qkv = F.linear(ht, self.w_qkv)
        q_raw, k_raw, v_raw = torch.split(qkv, [D, r * D, r * D], dim=-1)
        qh = F.normalize(q_raw.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        ks = F.normalize(k_raw.view(B, T, r, H, Dh).permute(0, 3, 1, 2, 4), dim=-1, eps=1e-6)
        vs = v_raw.view(B, T, r, H, Dh).permute(0, 3, 1, 2, 4)

        o = cartan_rankr_delta_field(qh, ks, vs, beta, etas, chi0=self.chi0, chunk_size=self.chunk_size)
        o = o.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        ff = F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)
        return x + ff

    @torch.no_grad()
    def step_stream(self, x_t: torch.Tensor, hist: torch.Tensor, chi: torch.Tensor):
        """Exact O(1) per-token update with state size identical to TrueDense-k1 (H * Dh * Dh)."""
        B, D = x_t.shape
        H, Dh, r = self.H, self.Dh, self.r
        h = self.n1(x_t)
        ht = h
        for tau in range(self.conv_k - 1):
            ht = ht + self.conv_taps[tau].view(1, D) * hist[:, tau]

        beta = torch.sigmoid(self.beta_head(ht)).clamp(0.05, 1.0)  # (B, H)
        etas = (2.0 * torch.sigmoid(self.eta_head(ht))).view(B, H, r).clamp(0.01, 2.0)

        qkv = F.linear(ht, self.w_qkv)
        q_raw, k_raw, v_raw = torch.split(qkv, [D, r * D, r * D], dim=-1)
        qh = F.normalize(q_raw.view(B, H, Dh), dim=-1, eps=1e-6)
        ks = F.normalize(k_raw.view(B, r, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vs = v_raw.view(B, r, H, Dh).transpose(1, 2)

        cur_chi = chi
        for j in range(r):
            bj = beta.view(B, H, 1, 1) if j == r - 1 else 1.0
            ej = etas[:, :, j].view(B, H, 1)
            kj = ks[:, :, j]
            vj = vs[:, :, j]
            b_chi = bj * cur_chi
            pred = torch.matmul(b_chi, kj.unsqueeze(-1)).squeeze(-1)
            cur_chi = b_chi + torch.matmul((ej * (vj - pred)).unsqueeze(-1), kj.unsqueeze(-2))

        o = torch.matmul(cur_chi, qh.unsqueeze(-1)).squeeze(-1).reshape(B, D)
        hop = F.linear(o, self.w_o) + (F.linear(hist[:, 0], self.w_lag1) if self.use_lag1 else 0.0)
        new_hist = torch.cat([h.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        x = x_t + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        ff = F.linear(F.silu(g + self.ff_bias.view(1, -1)) * val, self.w_ff_o)
        return x + ff, new_hist, cur_chi


class CartanDeltaNet(nn.Module):
    """Unified Cartan-DeltaNet LM / sequence model (r=1 matches TrueDense-k1; r=2 enables SO(Dh))."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 336,
        n_heads: int = 8,
        n_layers: int = 6,
        r_reflections: int = 2,
        ff_expand: float = 1.45,
        chunk_size: int = 32,
        conv_k: int = 4,
        use_lag1: bool = True,
        use_chi0: bool = True,
        init_chi0_scale: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.Dh = d_model // n_heads
        self.n_layers = n_layers
        self.r_reflections = r_reflections
        self.conv_k = conv_k

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                CartanDeltaBlock(
                    d_model, n_heads, r_reflections, ff_expand, chunk_size, conv_k,
                    use_lag1=use_lag1, use_chi0=use_chi0, init_chi0_scale=init_chi0_scale,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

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

    def init_stream_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        cache = []
        for blk in self.blocks:
            hist = torch.zeros(batch_size, self.conv_k - 1, self.d_model, device=device, dtype=dtype)
            if blk.chi0 is not None:
                chi = blk.chi0.to(dtype).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
            else:
                chi = torch.zeros(batch_size, self.n_heads, self.Dh, self.Dh, device=device, dtype=dtype)
            cache.append((hist, chi))
        return cache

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
    # 1. Exact Cartan-Dieudonne SO(Dh) orthogonality + exact 180-deg rotation when k1 perp k2
    d = 5
    k1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    k2 = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    eye = torch.eye(d)
    R180 = (eye - 2.0 * torch.outer(k2, k2)) @ (eye - 2.0 * torch.outer(k1, k1))
    assert (torch.linalg.det(R180) - 1.0).abs().item() < 1e-6
    assert (R180.T @ R180 - eye).abs().max().item() < 1e-6
    assert (R180[:2, :2] + torch.eye(2)).abs().max().item() < 1e-6  # exact -I_2 = 180 deg rotation!

    # 2. CartanUnitaryTracker exact SO(5) state, causality, streaming, QAT normalized reflections, & grads
    um = CartanUnitaryTracker(vocab_size=60, n_heads=4, d_rot=5, r_reflections=2, d_hid=64, qat_q4=False)
    um.eval()
    xu = torch.randint(0, 60, (2, 24))
    xu2 = xu.clone()
    xu2[:, 12:] = (xu2[:, 12:] + 1) % 60
    with torch.no_grad():
        ul1, _, _, uS = um(xu, return_extras=True)
        ul2, _ = um(xu2)
        uc = (ul1[:, :12] - ul2[:, :12]).abs().max().item()
        uorth = (torch.matmul(uS.transpose(-1, -2), uS) - eye).abs().max().item()
        udet = (torch.linalg.det(uS) - 1.0).abs().max().item()
        assert uc < 1e-5 and uorth < 1e-4 and udet < 1e-4
        ucache = um.init_stream_cache(2, xu.device)
        us_outs = []
        for t in range(24):
            lt, ucache = um.step_stream(xu[:, t], ucache)
            us_outs.append(lt)
        ustream = (torch.stack(us_outs, dim=1) - ul1).abs().max().item()
        assert ustream < 1e-4

        # Verify CartanUnitaryTracker matches cartan_rankr_delta_field(v=0, beta=1, eta=2, chi0=I) identically!
        ks_u = um._unit_keys(xu[:1])  # (1, T, H, r, d)
        T_u = xu.shape[1]
        ks_f = ks_u.transpose(1, 2)  # (1, H, T, r, d)
        vs_f = torch.zeros_like(ks_f)
        beta_f = torch.ones(1, um.H, T_u)
        etas_f = torch.full((1, um.H, T_u, um.r), 2.0)
        chi0_f = eye.view(1, d, d).expand(um.H, d, d).clone()
        cols = []
        for j in range(d):
            ej = torch.zeros(1, um.H, T_u, d)
            ej[..., j] = 1.0
            cols.append(cartan_rankr_delta_field(ej, ks_f, vs_f, beta_f, etas_f, chi0=chi0_f, chunk_size=16, use_triton=False))
        chi_via_wy = torch.stack(cols, dim=-1)  # (1, H, T, d, d)
        # chi_t = chi_{t-1} H_1 H_2 = (S_t)^T where S_t = H_2 H_1 S_{t-1}
        wy_grp_err = (chi_via_wy.transpose(-1, -2) - uS[:1]).abs().max().item()
        assert wy_grp_err < 1e-4, f"WY vs Unitary scan mismatch: {wy_grp_err}"

    # Verify QAT4 preserves exact orthogonality after quantization
    um.qat_q4 = True
    with torch.no_grad():
        _, _, _, uSq = um(xu, return_extras=True)
        qorth = (torch.matmul(uSq.transpose(-1, -2), uSq) - eye).abs().max().item()
        assert qorth < 1e-4, f"QAT4 broke orthogonality: {qorth}"
    um.train()
    um(xu)[0].pow(2).mean().backward()
    for nm, p in um.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad CartanUnitary.{nm}"

    # Verify near-identity paired reflections (H2 H1 = I + O(eps))
    un = CartanUnitaryTracker(vocab_size=60, n_heads=4, d_rot=5, r_reflections=2, d_hid=64, near_id_eps=0.05)
    un.eval()
    with torch.no_grad():
        Mn = un._step_matrices(xu[:1])
        near_id_err = (Mn - eye).abs().max().item()
        assert near_id_err < 0.35, f"Near-id init too far from I: {near_id_err}"
        _, _, _, nS = un(xu, return_extras=True)
        north = (torch.matmul(nS.transpose(-1, -2), nS) - eye).abs().max().item()
        ndet = (torch.linalg.det(nS) - 1.0).abs().max().item()
        assert north < 1e-4 and ndet < 1e-4, f"Near-id SO(5) failed: orth={north}, det={ndet}"
        un.qat_q4 = True
        _, _, _, nSq = un(xu, return_extras=True)
        nqorth = (torch.matmul(nSq.transpose(-1, -2), nSq) - eye).abs().max().item()
        assert nqorth < 1e-4, f"Near-id QAT4 broke orthogonality: {nqorth}"
    un.train()
    un(xu)[0].pow(2).mean().backward()
    for nm, p in un.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad CartanNearID.{nm}"

    # 3. CartanDeltaNet (r=2, learned chi0) causality, stream parity, T=0..3 boundaries, and finite grads
    m = CartanDeltaNet(vocab_size=32, d_model=32, n_heads=4, n_layers=3, r_reflections=2, ff_expand=1.5, chunk_size=16, use_chi0=True)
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
        assert cdiff < 1e-5, f"CartanDeltaNet causality leak: {cdiff}"
        cache = m.init_stream_cache(2, x.device)
        s_outs = []
        for t in range(24):
            lt, cache = m.step_stream(x[:, t], cache)
            s_outs.append(lt)
        serr = (torch.stack(s_outs, dim=1) - l1).abs().max().item()
        assert serr < 1e-4, f"CartanDeltaNet stream mismatch: {serr}"
    m.train()
    m(x)[0].pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad CartanDeltaNet.{nm}"

    print(
        f"cartan_delta.self_check PASSED | so5_orth={uorth:.2e} | so5_det={udet:.2e} | qat4_orth={qorth:.2e} | "
        f"wy_grp={wy_grp_err:.2e} | causal={cdiff:.2e} | stream={serr:.2e}"
    )


if __name__ == "__main__":
    self_check()
