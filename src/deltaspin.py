"""Novel architecture extension beyond @cirnosad: DeltaSpin-LLG.

Three first-principles upgrades over fixed-EMA SU(2)+LLG:
  1. Associative Spin-Tensor Glial Field (Chunked Parallel Delta-Rule on unit S^2 spins):
     Replaces the content-blind fixed-decay EMA glial average with an error-correcting
     associative susceptibility tensor chi_t updated by unit-norm spin keys/values:
       chi_t = beta_t * chi_{t-1} + eta_t * (v_t - beta_t * chi_{t-1} k_t) k_t^T
     Spectral norm is strictly <= beta_t < 1 by construction (zero Norm, zero RoPE, O(T)).
  2. State-Dependent Adaptive Gilbert Damping alpha(m, H):
     Spins precess freely when misaligned with H_eff, then damp hard near equilibrium.
  3. Stochastic-Depth Attractor Training (K ~ Uniform[k_min, k_max] + late-step supervision):
     Prevents finite-horizon circuit overfitting so extra test-time steps (K=4 -> 8 -> 16)
     hold or improve accuracy instead of drifting.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import cayley_rotate_s2

USE_TRITON_WY = True

try:
    from triton_wy import TRITON_AVAILABLE as _TRITON_WY_AVAILABLE
    from triton_wy import triton_wy_delta_rule as _triton_wy_delta_rule
except Exception:
    _TRITON_WY_AVAILABLE = False
    _triton_wy_delta_rule = None


def chunked_delta_spin_field(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chunk_size: int = 32,
    chi0: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Exact batched WY-form chunked parallel Delta-Rule associative memory in O(T) time.

    Args:
        q, k: (B, H, T, Dk) unit-normalized spin query/key vectors (||k||_2 == 1).
        v:    (B, H, T, Dv) spin value vectors.
        beta: (B, H, T) decay rates in (0, 1].
        eta:  (B, H, T) write rates in (0, 2] (Householder reflections for eta > 1).
        chi0: Optional initial state (B, H, Dv, Dk) or (H, Dv, Dk).
        use_triton: Override global USE_TRITON_WY toggle.
    Returns:
        o:    (B, H, T, Dv) strictly causal associative readout chi_t @ q_t.
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if T == 0:
        return v.new_empty(B, H, 0, Dv)
    do_triton = USE_TRITON_WY if use_triton is None else use_triton
    if (
        do_triton
        and _TRITON_WY_AVAILABLE
        and _triton_wy_delta_rule is not None
        and q.is_cuda
        and Dk <= 128
        and Dv <= 128
        and chunk_size in (16, 32, 64)
    ):
        return _triton_wy_delta_rule(q, k, v, beta, eta, chi0=chi0, chunk_size=chunk_size)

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

    # Hybrid bf16/fp32 WY: keep log-decay & solve_triangular in fp32 (CUDA lacks bf16 solve_triangular),
    # while GEMMs run in caller dtype (bf16 Tensor Cores). Allow exact beta=1.0 (log(1.0)=0.0).
    with torch.amp.autocast(device_type=device.type, enabled=False):
        b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0)
        e_c = eta.float().view(B, H, n_chunks, L)
        k_f = k_c.float()
        v_f = v_c.float()

        log_P = torch.cumsum(torch.log(b_c), dim=-1)  # (B, H, N, L)
        P_f = torch.exp(log_P)
        tril_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
        strict_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        diff = (log_P.unsqueeze(-1) - log_P.unsqueeze(-2)).clamp(max=0.0)
        gamma_tril_f = torch.exp(diff) * tril_mask
        gamma_strict_f = torch.exp(diff) * strict_mask
        eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, 1, L, L)

        kk = torch.matmul(k_f, k_f.transpose(-1, -2))  # (B, H, N, L, L)
        M = eye + e_c.unsqueeze(-1) * gamma_strict_f * kk
        rhs = torch.cat([(e_c * P_f).unsqueeze(-1) * k_f, e_c.unsqueeze(-1) * v_f], dim=-1)
        sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        W_f, U0_f = sol.split([Dk, Dv], dim=-1)
        p_end_f = P_f[..., -1:].unsqueeze(-1)
        k_scaled_f = k_f * torch.exp((log_P[..., -1:] - log_P).clamp(max=0.0)).unsqueeze(-1)
        del kk, M, gamma_strict_f, rhs, sol

    W = W_f.to(in_dtype)
    U0 = U0_f.to(in_dtype)
    P = P_f.to(in_dtype)
    gamma_tril = gamma_tril_f.to(in_dtype)
    qk_g = torch.matmul(q_c, k_c.transpose(-1, -2)) * gamma_tril
    if chi0 is None and n_chunks == 1:
        return torch.matmul(qk_g, U0).reshape(B, H, T_pad, Dv)[:, :, :T]

    # Minimal sequential inter-chunk scan (2 small GEMMs per chunk)
    p_end = p_end_f.to(in_dtype)
    k_scaled = k_scaled_f.to(in_dtype)
    if chi0 is None:
        chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=in_dtype)
    elif chi0.ndim == 3:
        chi = chi0.to(in_dtype).unsqueeze(0).expand(B, H, Dv, Dk).contiguous()
    else:
        chi = chi0.to(in_dtype).contiguous()
    U_list, chi_list = [], []
    for c in range(n_chunks):
        chi_list.append(chi)
        uc = U0[:, :, c] - torch.matmul(W[:, :, c], chi.transpose(-1, -2))
        U_list.append(uc)
        chi = p_end[:, :, c] * chi + torch.matmul(uc.transpose(-1, -2), k_scaled[:, :, c])

    U_all = torch.stack(U_list, dim=2)
    chi_all = torch.stack(chi_list, dim=2)
    o_prev = P.unsqueeze(-1) * torch.matmul(q_c, chi_all.transpose(-1, -2))
    o_intra = torch.matmul(qk_g, U_all)
    return (o_prev + o_intra).reshape(B, H, T_pad, Dv)[:, :, :T]


class DeltaSpinLLG(nn.Module):
    """Associative Spin-Tensor Field + Adaptive-Damping Cayley LLG on S^2 (Zero Norm, Zero RoPE)."""

    def __init__(
        self,
        vocab_size: int,
        n_spins: int = 64,
        n_heads: int = 8,
        n_loops: int = 4,
        adaptive_alpha: bool = True,
        stochastic_depth: bool = True,
        field_bound: float = 4.0,
        chunk_size: int = 32,
    ):
        super().__init__()
        assert n_spins % n_heads == 0, "n_spins must be divisible by n_heads"
        self.vocab_size = vocab_size
        self.n_spins = n_spins
        self.n_heads = n_heads
        self.spins_per_head = n_spins // n_heads
        self.d_head = self.spins_per_head * 3
        self.n_loops = n_loops
        self.adaptive_alpha = adaptive_alpha
        self.stochastic_depth = stochastic_depth
        self.field_bound = field_bound
        self.chunk_size = chunk_size

        # Token injection onto S^2
        self.tok_emb = nn.Embedding(vocab_size, n_spins * 3)
        nn.init.normal_(self.tok_emb.weight, std=0.5)

        # Spin-space projections for associative delta field (acting on C spins, 3D-equivariant + local 3x3)
        self.q_mix = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.k_mix = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.v_mix = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.o_mix = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))

        # Input-selective decay beta_t and write rate eta_t per head (conditioned on spin coordinates)
        self.beta_proj = nn.Linear(n_spins * 3, n_heads, bias=True)
        nn.init.zeros_(self.beta_proj.weight)
        # Span fast to ultra-slow associative retention across heads
        init_b = torch.linspace(0.75, 0.992, n_heads)
        self.beta_proj.bias.data.copy_(torch.logit(init_b))

        self.eta_proj = nn.Linear(n_spins * 3, n_heads, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        nn.init.constant_(self.eta_proj.bias, -0.5)

        # Short local conv (kernel=2 causal) inside spin space for crisp bigram transitions
        self.local_prev = nn.Parameter(torch.randn(n_spins, n_spins) * (0.3 / math.sqrt(n_spins)))

        # Local Heisenberg exchange + per-spin 3x3 anisotropy
        self.J_local = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.aniso = nn.Parameter(torch.eye(3).unsqueeze(0).repeat(n_spins, 1, 1) * 0.2)

        # LLG dynamics: base damping alpha0, alignment-adaptive gain alpha1, precession gamma
        self.raw_alpha0 = nn.Parameter(torch.full((n_spins,), 0.3))
        self.raw_alpha1 = nn.Parameter(torch.full((n_spins,), 0.8)) if adaptive_alpha else None
        self.gamma = nn.Parameter(torch.full((n_spins,), 1.0))
        self.raw_dt = nn.Parameter(torch.tensor(0.0))

        # Unburied linear readout directly from S^2 coordinates
        self.head = nn.Linear(n_spins * 3, vocab_size, bias=True)

    def _associative_glial_field(self, m: torch.Tensor) -> torch.Tensor:
        """Compute O(T) unit-spin Delta-Rule associative susceptibility field."""
        B, T, C, _ = m.shape
        H, Dh = self.n_heads, self.d_head
        flat = m.reshape(B, T, C * 3)

        # Project spins into Q, K, V and unit-normalize Q, K per head (guaranteed ||k||=1 contraction!)
        q = torch.einsum("ij,btjd->btid", self.q_mix, m).reshape(B, T, H, Dh).transpose(1, 2)
        k = torch.einsum("ij,btjd->btid", self.k_mix, m).reshape(B, T, H, Dh).transpose(1, 2)
        v = torch.einsum("ij,btjd->btid", self.v_mix, m).reshape(B, T, H, Dh).transpose(1, 2)
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)

        beta = torch.sigmoid(self.beta_proj(flat)).transpose(1, 2).clamp(0.1, 0.998)  # (B, H, T)
        eta = torch.sigmoid(self.eta_proj(flat)).transpose(1, 2).clamp(0.01, 0.99)   # (B, H, T)

        assoc = chunked_delta_spin_field(q, k, v, beta, eta, chunk_size=self.chunk_size)  # (B, H, T, Dh)
        assoc = assoc.transpose(1, 2).reshape(B, T, C, 3)
        h_assoc = torch.einsum("ij,btjd->btid", self.o_mix, assoc)

        # Strictly causal 1-step lag spin coupling (captures exact adjacent-byte transitions)
        m_prev = F.pad(m[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0)
        h_lag = torch.einsum("ij,btjd->btid", self.local_prev, m_prev)
        return h_assoc + h_lag

    def _effective_field(self, m: torch.Tensor, u: torch.Tensor, h_glial: torch.Tensor) -> torch.Tensor:
        h_ex = torch.einsum("ij,btjd->btid", self.J_local, m)
        h_an = torch.einsum("ide,btie->btid", self.aniso, m)
        h = u + h_ex + h_an + h_glial
        h_norm = h.norm(dim=-1, keepdim=True)
        return h * (self.field_bound / (self.field_bound + h_norm))

    def _adaptive_alpha(self, m: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        a0 = (F.softplus(self.raw_alpha0) + 0.15).view(1, 1, -1, 1)
        if not self.adaptive_alpha or self.raw_alpha1 is None:
            return a0
        # Alignment cos(theta) in [-1, 1]: low damping when misaligned (precess/explore),
        # stronger damping when aligned (lock onto fixed-point attractor)
        h_hat = F.normalize(h, dim=-1, eps=1e-6)
        align = 0.5 * (1.0 + (m * h_hat).sum(dim=-1, keepdim=True))  # in [0, 1]
        a1 = F.softplus(self.raw_alpha1).view(1, 1, -1, 1)
        return a0 + a1 * align

    def _llg_step(self, m: torch.Tensor, u: torch.Tensor, h_glial: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma.view(1, 1, -1, 1)
        dt = (F.softplus(self.raw_dt) + 0.05).clamp(max=1.2)

        h1 = self._effective_field(m, u, h_glial)
        a1 = self._adaptive_alpha(m, h1)
        w1 = (gamma * h1 + a1 * torch.cross(m, h1, dim=-1)) / (1.0 + a1 * a1)
        m_mid = cayley_rotate_s2(m, w1, 0.5 * dt)

        h2 = self._effective_field(m_mid, u, h_glial)
        a2 = self._adaptive_alpha(m_mid, h2)
        w2 = (gamma * h2 + a2 * torch.cross(m_mid, h2, dim=-1)) / (1.0 + a2 * a2)
        return cayley_rotate_s2(m, w2, dt)

    def init_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        u = self.tok_emb(x).view(B, T, self.n_spins, 3)
        z0 = torch.zeros_like(u)
        z0[..., 2] = 0.5
        return F.normalize(u + z0, dim=-1, eps=1e-6), u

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
            # Sample K in {n_loops-1, n_loops, n_loops+1, n_loops+2} so model learns true fixed point
            K = int(torch.randint(max(2, self.n_loops - 1), self.n_loops + 3, (1,)).item())
        else:
            K = self.n_loops

        m, u = self.init_state(x)
        if init_perturb is not None:
            m = F.normalize(m + init_perturb, dim=-1, eps=1e-6)

        # Refresh associative glial field every 2 LLG spin relaxation steps (fast + iterative retrieval!)
        h_glial = self._associative_glial_field(m)
        prev_m = m
        prev_logits = None
        for step in range(K):
            if step > 0 and step % 2 == 0:
                h_glial = self._associative_glial_field(m)
            prev_m = m
            m = self._llg_step(m, u, h_glial)
            if step == K - 2:
                prev_logits = self.head(m.reshape(x.shape[0], x.shape[1], -1))

        flat = m.reshape(x.shape[0], x.shape[1], -1)
        if channel_mask is not None:
            flat = flat * channel_mask.view(1, 1, -1)
        logits = self.head(flat)

        # Attractor consistency loss: final two steps must agree in both spin space and logit space
        fp_loss = (m - prev_m).pow(2).mean()
        if prev_logits is not None:
            fp_loss = fp_loss + 0.1 * (logits - prev_logits.detach()).pow(2).mean()

        if return_extras:
            return logits, fp_loss, flat, m
        return logits, fp_loss


def self_check():
    """Verify exact equivalence of chunked Delta-Rule vs sequential loop, S^2 norm, and causality."""
    torch.manual_seed(0)
    B, H, T, Dk, Dv = 2, 3, 50, 6, 6  # non-multiple of chunk_size=16 to test padding!
    q = F.normalize(torch.randn(B, H, T, Dk), dim=-1)
    k = F.normalize(torch.randn(B, H, T, Dk), dim=-1)
    v = torch.randn(B, H, T, Dv)
    beta = torch.sigmoid(torch.randn(B, H, T)) * 0.4 + 0.55
    eta = torch.sigmoid(torch.randn(B, H, T)) * 0.8 + 0.1

    # 1. Exact sequential ground truth
    chi = torch.zeros(B, H, Dv, Dk)
    seq_outs = []
    for t in range(T):
        bt = beta[:, :, t : t + 1].unsqueeze(-1)
        et = eta[:, :, t : t + 1].unsqueeze(-1)
        kt = k[:, :, t].unsqueeze(-1)  # (B, H, Dk, 1)
        vt = v[:, :, t].unsqueeze(-1)  # (B, H, Dv, 1)
        qt = q[:, :, t].unsqueeze(-1)
        pred = torch.matmul(bt * chi, kt)
        u = et * (vt - pred)
        chi = bt * chi + torch.matmul(u, kt.transpose(-1, -2))
        seq_outs.append(torch.matmul(chi, qt).squeeze(-1))
    o_seq = torch.stack(seq_outs, dim=2)
    o_chunk = chunked_delta_spin_field(q, k, v, beta, eta, chunk_size=16)
    eq_err = (o_seq - o_chunk).abs().max().item()
    assert eq_err < 1e-4, f"chunked vs sequential mismatch: {eq_err}"

    # 1b. Boundary & adversarial gradient stress test (T=0, T=1, beta=0.05 underflow, eta=1.99 repeated keys)
    assert chunked_delta_spin_field(q[:, :, :0], k[:, :, :0], v[:, :, :0], beta[:, :, :0], eta[:, :, :0]).shape[2] == 0
    o1_c = chunked_delta_spin_field(q[:, :, :1], k[:, :, :1], v[:, :, :1], beta[:, :, :1], eta[:, :, :1], chunk_size=16)
    assert (o1_c - o_seq[:, :, :1]).abs().max().item() < 1e-5, "T=1 mismatch"
    q_adv = F.normalize(torch.randn(1, 2, 70, 8), dim=-1).requires_grad_(True)
    k_adv = F.normalize(torch.randn(1, 2, 70, 8), dim=-1)
    k_adv[:, :, 5:45] = k_adv[:, :, 5:6]
    k_adv = k_adv.detach().requires_grad_(True)
    v_adv = torch.randn(1, 2, 70, 8, requires_grad=True)
    b_adv = torch.full((1, 2, 70), 0.05, requires_grad=True)
    e_adv = torch.full((1, 2, 70), 1.99, requires_grad=True)
    o_adv = chunked_delta_spin_field(q_adv, k_adv, v_adv, b_adv, e_adv, chunk_size=64)
    assert torch.isfinite(o_adv).all(), "non-finite output on beta=0.05/eta=1.99"
    o_adv.pow(2).mean().backward()
    for t_name, t_var in [("q", q_adv), ("k", k_adv), ("v", v_adv), ("beta", b_adv), ("eta", e_adv)]:
        assert t_var.grad is not None and torch.isfinite(t_var.grad).all(), f"non-finite grad on {t_name}"

    # 2. Full DeltaSpinLLG unit-sphere norm, strict causality, and finite grads
    m = DeltaSpinLLG(vocab_size=32, n_spins=16, n_heads=4, n_loops=4, stochastic_depth=False, chunk_size=16)
    x = torch.randint(0, 32, (2, 24))
    logits, fp, flat, spins = m(x, return_extras=True)
    norms = spins.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), f"norm drift: {norms.min()}..{norms.max()}"

    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 32
    logits2, _ = m(x2)
    cdiff = (logits[:, :12] - logits2[:, :12]).abs().max().item()
    assert cdiff < 1e-5, f"causality leak: {cdiff}"

    (logits.pow(2).mean() + 0.1 * fp).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"

    print(
        f"deltaspin.self_check PASSED (chunk_eq_err={eq_err:.2e}, "
        f"norm_err={(norms - 1).abs().max().item():.2e}, causal_err={cdiff:.2e})"
    )


if __name__ == "__main__":
    self_check()
