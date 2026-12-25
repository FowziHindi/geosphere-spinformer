"""Minimal, parameter-matched models for testing @cirnosad's SU(2)+LLG+Glial claims.

Models:
  - SU2Spinformer: Unit S^2 spins updated via exact SU(2) Cayley LLG rotation
    with O(T) causal multi-timescale glial field, zero Norm/RoPE, unburied linear readout.
    Set use_llg=False for the overdamped-only ablation (gamma=0).
  - LoopedGPT: Weight-tied Pre-RMSNorm causal Transformer with RoPE, looped K times.
  - StandardGPT: Multi-layer Pre-RMSNorm causal Transformer with RoPE.
  - GRUControl: Causal GRU baseline for pruning and sequence controls.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_multi_ema(x: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
    """Exact O(T log T) causal multi-timescale EMA via zero-padded FFT.

    Args:
        x: (B, T, S, D) input sequence split across S timescales.
        betas: (S,) decay rates in (0, 1).
    Returns:
        (B, T, S, D) strictly causal exponential moving averages.
    """
    B, T, S, D = x.shape
    t = torch.arange(T, device=x.device, dtype=x.dtype)
    # k[s, tau] = (1 - beta_s) * beta_s^tau
    log_b = torch.log(betas.clamp(1e-5, 1.0 - 1e-5)).unsqueeze(1)  # (S, 1)
    k = (1.0 - betas).unsqueeze(1) * torch.exp(log_b * t.unsqueeze(0))  # (S, T)
    n_fft = 1 << (2 * T - 1).bit_length()
    x_f = torch.fft.rfft(x.permute(0, 2, 3, 1), n=n_fft, dim=-1)  # (B, S, D, F)
    k_f = torch.fft.rfft(k, n=n_fft, dim=-1).view(1, S, 1, -1)
    y = torch.fft.irfft(x_f * k_f, n=n_fft, dim=-1)[..., :T]
    return y.permute(0, 3, 1, 2).contiguous()


def cayley_rotate_s2(m: torch.Tensor, omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Exact unit-sphere-preserving SU(2) Cayley rotation for dm/dt = omega x m.

    For v = (dt/2) * omega, q = (1, v)/sqrt(1 + |v|^2) in SU(2),
    m_new = q m q^-1 preserves ||m||_2 == 1 identically with no 0/0 singularity.
    """
    v = 0.5 * dt * omega
    v2 = (v * v).sum(dim=-1, keepdim=True)
    v_dot_m = (v * m).sum(dim=-1, keepdim=True)
    v_cross_m = torch.cross(v, m, dim=-1)
    return ((1.0 - v2) * m + 2.0 * v_cross_m + 2.0 * v_dot_m * v) / (1.0 + v2)


class SU2Spinformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_spins: int = 48,
        n_scales: int = 4,
        n_loops: int = 6,
        use_llg: bool = True,
        field_bound: float = 4.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_spins = n_spins
        self.n_scales = n_scales
        self.n_loops = n_loops
        self.use_llg = use_llg
        self.field_bound = field_bound

        # Direct token injection into spin field (zero LayerNorm, zero RoPE)
        self.tok_emb = nn.Embedding(vocab_size, n_spins * 3)
        nn.init.normal_(self.tok_emb.weight, std=0.5)

        # Heisenberg scalar exchange (C x C) + per-spin 3x3 local anisotropy
        self.J_local = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.aniso = nn.Parameter(torch.eye(3).unsqueeze(0).repeat(n_spins, 1, 1) * 0.2)

        # Non-local glial field: project spins into S timescale bands, EMA causally, mix back
        assert n_spins % n_scales == 0, "n_spins must be divisible by n_scales"
        self.glial_in = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))
        self.glial_out = nn.Parameter(torch.randn(n_spins, n_spins) * (0.5 / math.sqrt(n_spins)))

        # Log-spaced initial decay timescales spanning short to long context
        init_betas = torch.tensor([0.35, 0.75, 0.93, 0.988][:n_scales])
        if n_scales > 4:
            init_betas = 1.0 - torch.logspace(-0.4, -2.5, n_scales)
        self.decay_logits = nn.Parameter(torch.logit(init_betas.clamp(0.05, 0.995)))

        # LLG dynamics parameters: strictly positive damping alpha, optional precession gamma
        self.raw_alpha = nn.Parameter(torch.full((n_spins,), 0.5))
        if use_llg:
            self.gamma = nn.Parameter(torch.full((n_spins,), 1.0))
        else:
            self.register_buffer("gamma", torch.zeros(n_spins))
        self.raw_dt = nn.Parameter(torch.tensor(0.0))  # softplus -> ~0.69

        # Unburied linear readout directly from S^2 coordinates (0% buried MLP)
        self.head = nn.Linear(n_spins * 3, vocab_size, bias=True)

    def _effective_field(self, m: torch.Tensor, u: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # m, u: (B, T, C, 3)
        B, T, C, _ = m.shape
        S = self.n_scales
        G = C // S

        # Local Heisenberg exchange + 3x3 anisotropy
        h_ex = torch.einsum("ij,btjd->btid", self.J_local, m)
        h_an = torch.einsum("ide,btie->btid", self.aniso, m)

        # Causal non-local glial mean field across S timescales
        z = torch.einsum("ij,btjd->btid", self.glial_in, m).reshape(B, T, S, G * 3)
        betas = torch.sigmoid(self.decay_logits).clamp(0.05, 0.998)
        g = causal_multi_ema(z, betas).reshape(B, T, C, 3)
        h_gl = torch.einsum("ij,btjd->btid", self.glial_out, g)

        h = u + h_ex + h_an + h_gl
        # Smooth radial saturation so bounded LLG stays stable for any loop count
        h_norm = h.norm(dim=-1, keepdim=True)
        h = h * (self.field_bound / (self.field_bound + h_norm))
        if mask is not None:
            h = h * mask
        return h

    def _llg_step(self, m: torch.Tensor, u: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        alpha = (F.softplus(self.raw_alpha) + 0.1).view(1, 1, -1, 1)
        gamma = self.gamma.view(1, 1, -1, 1)
        dt = (F.softplus(self.raw_dt) + 0.05).clamp(max=1.5)
        inv_denom = 1.0 / (1.0 + alpha * alpha)

        # Midpoint Cayley step (2nd-order geometric integrator on S^2)
        h1 = self._effective_field(m, u, mask)
        w1 = inv_denom * (gamma * h1 + alpha * torch.cross(m, h1, dim=-1))
        m_mid = cayley_rotate_s2(m, w1, 0.5 * dt)

        h2 = self._effective_field(m_mid, u, mask)
        w2 = inv_denom * (gamma * h2 + alpha * torch.cross(m_mid, h2, dim=-1))
        return cayley_rotate_s2(m, w2, dt)

    def init_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        u = self.tok_emb(x).view(B, T, self.n_spins, 3)
        # Anchor initial state cleanly on S^2
        z0 = torch.zeros_like(u)
        z0[..., 2] = 0.5
        m0 = F.normalize(u + z0, dim=-1, eps=1e-6)
        return m0, u

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        K = self.n_loops if n_loops is None else n_loops
        m, u = self.init_state(x)
        if init_perturb is not None:
            m = F.normalize(m + init_perturb, dim=-1, eps=1e-6)
        mask = None if channel_mask is None else channel_mask.view(1, 1, self.n_spins, 1)
        if mask is not None:
            u = u * mask

        prev_m = m
        for _ in range(K):
            prev_m = m
            m = self._llg_step(m, u, mask)

        fp_loss = (m - prev_m).pow(2).mean()
        flat = (m * mask if mask is not None else m).reshape(x.shape[0], x.shape[1], -1)
        logits = self.head(flat)
        if return_extras:
            return logits, fp_loss, flat, m
        return logits, fp_loss


# --- Fair Transformer & GRU Controls ---

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def apply_rope(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0):
    # q, k: (B, H, T, Dh); compute trig in fp32 so bf16 doesn't quantize large positions T > 256
    T, Dh = q.shape[-2], q.shape[-1]
    half = Dh // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs)  # (T, half)
    cos = ang.cos().to(q.dtype)[None, None, :, :]
    sin = ang.sin().to(q.dtype)[None, None, :, :]

    def rot(t):
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return rot(q), rot(k)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: float = 2.0):
        super().__init__()
        assert d_model % (2 * n_heads) == 0, "d_model must be divisible by 2*n_heads for RoPE"
        self.n_heads = n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        d_ff = int(d_model * ff_mult)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        dh = D // self.n_heads
        q = q.view(B, T, self.n_heads, dh).transpose(1, 2)
        k = k.view(B, T, self.n_heads, dh).transpose(1, 2)
        v = v.view(B, T, self.n_heads, dh).transpose(1, 2)
        q, k = apply_rope(q, k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.w2(F.silu(self.w1(self.n2(x))))
        return x


class LoopedGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 96, n_heads: int = 4, n_loops: int = 6, ff_mult: int = 2):
        super().__init__()
        self.n_loops = n_loops
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.block = TransformerBlock(d_model, n_heads, ff_mult)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        K = self.n_loops if n_loops is None else n_loops
        h = self.tok_emb(x)
        if init_perturb is not None:
            h = h + init_perturb
        prev_h = h
        for _ in range(K):
            prev_h = h
            h = self.block(h)
            if channel_mask is not None:
                h = h * channel_mask.view(1, 1, -1)
        fp_loss = (h - prev_h).pow(2).mean()
        out = self.norm(h)
        if channel_mask is not None:
            out = out * channel_mask.view(1, 1, -1)
        logits = self.head(out)
        if return_extras:
            return logits, fp_loss, out, h
        return logits, fp_loss


class StandardGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 4, ff_mult: int = 2):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        h = self.tok_emb(x)
        if init_perturb is not None:
            h = h + init_perturb
        for blk in self.blocks:
            h = blk(h)
        out = self.norm(h)
        if channel_mask is not None:
            out = out * channel_mask.view(1, 1, -1)
        logits = self.head(out)
        zero = torch.tensor(0.0, device=x.device)
        if return_extras:
            return logits, zero, out, h
        return logits, zero


class GRUControl(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 1):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        emb = self.tok_emb(x)
        if init_perturb is not None:
            emb = emb + init_perturb
        h, _ = self.gru(emb)
        if channel_mask is not None:
            h = h * channel_mask.view(1, 1, -1)
        logits = self.head(h)
        zero = torch.tensor(0.0, device=x.device)
        if return_extras:
            return logits, zero, h, h
        return logits, zero


class EpisodicCopyRadar(nn.Module):
    """Tier 2: Strictly causal zero-RoPE suffix-match copy bias (n=2,3,4 bytes).

    At position t (predicting x_{t+1}), finds earlier j < t whose n-byte suffix matches
    the suffix ending at t, weights by recency & match length, and boosts x_{j+1} (j+1 <= t).
    """

    def __init__(self, vocab_size: int, d_gate_in: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.len_weights = nn.Parameter(torch.tensor([0.3, 0.7, 1.2]))  # n=2, 3, 4
        self.raw_decay = nn.Parameter(torch.tensor(-4.0))  # gentle recency decay over context
        self.gate_proj = nn.Linear(d_gate_in, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, 0.0)

    def forward(self, x: torch.Tensor, state_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        device = x.device
        # eq[b, t, j] = (x[b, t] == x[b, j])
        eq = x.unsqueeze(2) == x.unsqueeze(1)  # (B, T, T)
        # Strictly causal mask: j < t so target byte x[j+1] satisfies j+1 <= t
        idx = torch.arange(T, device=device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - j
        causal = dist > 0

        # Build exact n-byte suffix match masks via diagonal shifts
        m1 = eq
        pad1 = F.pad(m1[:, :-1, :-1], (1, 0, 1, 0), value=False)
        m2 = m1 & pad1
        pad2 = F.pad(m2[:, :-1, :-1], (1, 0, 1, 0), value=False)
        m3 = m1 & pad2
        pad3 = F.pad(m3[:, :-1, :-1], (1, 0, 1, 0), value=False)
        m4 = m1 & pad3

        w = F.softplus(self.len_weights)
        decay = F.softplus(self.raw_decay).clamp(max=0.2)
        recency = torch.exp(-decay * dist.clamp_min(0).to(state_flat.dtype)) * causal.to(state_flat.dtype)
        # Score(t, j) for earlier matching suffix j < t
        score = (w[0] * m2.to(state_flat.dtype) + w[1] * m3.to(state_flat.dtype) + w[2] * m4.to(state_flat.dtype)) * recency

        # Scatter-add score onto next byte x[:, j+1] (for j in 0..T-2; column T-1 is always 0 since j < t <= T-1)
        next_tok = x[:, 1:].unsqueeze(1).expand(B, T, T - 1)  # (B, T, T-1)
        copy_votes = torch.zeros(B, T, self.vocab_size, device=device, dtype=state_flat.dtype)
        copy_votes.scatter_add_(2, next_tok, score[:, :, :-1])
        copy_feat = torch.log1p(copy_votes)

        g_copy = F.softplus(self.gate_proj(state_flat))  # (B, T, 1), >= 0
        return g_copy * copy_feat, g_copy.mean()


class SparseNGramHash(nn.Module):
    """Tier 3: Strictly causal rolling byte n-gram hash table (n=2,3,4) with spin gate g."""

    def __init__(self, vocab_size: int, d_gate_in: int, n_buckets: int = 32768, d_hash: int = 16):
        super().__init__()
        self.n_buckets = n_buckets
        self.d_hash = d_hash
        self.table = nn.Embedding(n_buckets, d_hash)
        nn.init.zeros_(self.table.weight)
        self.out_proj = nn.Linear(d_hash, vocab_size, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.05)
        self.gate_proj = nn.Linear(d_gate_in, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, 0.0)

    def hash_bytes(self) -> int:
        return self.n_buckets * self.d_hash * 2  # fp16 footprint in bytes

    def forward(self, x: torch.Tensor, state_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly causal shifts: x0=x[t], x1=x[t-1], x2=x[t-2], x3=x[t-3]
        x0 = x
        x1 = F.pad(x[:, :-1], (1, 0), value=0)
        x2 = F.pad(x[:, :-2], (2, 0), value=0)
        x3 = F.pad(x[:, :-3], (3, 0), value=0)
        M = self.n_buckets
        h2 = ((x1 * 1315423911) ^ (x0 * 2654435761)) % M
        h3 = ((x2 * 1597334677) ^ (x1 * 2246822519) ^ (x0 * 3266489917)) % M
        h4 = ((x3 * 668265263) ^ (x2 * 2147483647) ^ (x1 * 374761393) ^ (x0 * 2654435761)) % M
        emb = self.table(h2) + self.table(h3) + self.table(h4)
        g = torch.sigmoid(self.gate_proj(state_flat))  # (B, T, 1) in (0, 1)
        return g * self.out_proj(emb), g.mean()


class CarbonBrainWrapper(nn.Module):
    """Wraps any base sequence model (SU2Spinformer or LoopedGPT) with Tier 2 Copy Radar and/or Tier 3 Hash."""

    def __init__(
        self,
        base: nn.Module,
        vocab_size: int,
        d_state: int,
        use_copy: bool = True,
        use_hash: bool = False,
        n_buckets: int = 32768,
        d_hash: int = 16,
    ):
        super().__init__()
        self.base = base
        self.n_loops = getattr(base, "n_loops", None)
        self.copy_radar = EpisodicCopyRadar(vocab_size, d_state) if use_copy else None
        self.hash_mem = SparseNGramHash(vocab_size, d_state, n_buckets=n_buckets, d_hash=d_hash) if use_hash else None
        self.last_gates: dict[str, float] = {}

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        init_perturb: torch.Tensor | None = None,
        channel_mask: torch.Tensor | None = None,
    ):
        logits, fp_loss, flat, state = self.base(
            x, n_loops=n_loops, return_extras=True, init_perturb=init_perturb, channel_mask=channel_mask
        )
        gates = {}
        if self.copy_radar is not None:
            c_logits, g_copy = self.copy_radar(x, flat)
            logits = logits + c_logits
            gates["g_copy"] = g_copy.item()
        if self.hash_mem is not None:
            h_logits, g_hash = self.hash_mem(x, flat)
            logits = logits + h_logits
            gates["g_hash"] = g_hash.item()
        self.last_gates = gates
        if return_extras:
            return logits, fp_loss, flat, state
        return logits, fp_loss


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def self_check():
    """Assert-based invariants: exact S^2 norm preservation, strict causality, finite grads."""
    torch.manual_seed(0)
    m = SU2Spinformer(vocab_size=32, n_spins=16, n_scales=4, n_loops=4, use_llg=True)
    x = torch.randint(0, 32, (2, 24))
    logits, fp, flat, spins = m(x, return_extras=True)

    # 1. Exact unit-sphere invariance
    norms = spins.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), f"norm drift: {norms.min()}..{norms.max()}"

    # 2. Strict causality: mutating future tokens must not change earlier outputs
    x2 = x.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 32
    logits2, _ = m(x2)
    diff = (logits[:, :12] - logits2[:, :12]).abs().max().item()
    assert diff < 1e-5, f"causality leak: max diff {diff}"

    # 3. Finite gradients through Cayley LLG + FFT glial field
    loss = logits.pow(2).mean() + 0.1 * fp
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"

    # 4. Strict causality + finite grads for 3-tier CarbonBrainWrapper (Copy Radar + Hash)
    cb = CarbonBrainWrapper(
        SU2Spinformer(vocab_size=32, n_spins=16, n_scales=4, n_loops=4, use_llg=True),
        vocab_size=32,
        d_state=48,
        use_copy=True,
        use_hash=True,
        n_buckets=256,
        d_hash=8,
    )
    # Give hash table non-zero weights so hash causality is actually tested
    nn.init.normal_(cb.hash_mem.table.weight, std=0.1)
    c1, cfp = cb(x)
    c2, _ = cb(x2)
    cdiff = (c1[:, :12] - c2[:, :12]).abs().max().item()
    assert cdiff < 1e-5, f"CarbonBrain causality leak: max diff {cdiff}"
    (c1.pow(2).mean() + 0.1 * cfp).backward()
    for name, p in cb.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on CarbonBrain.{name}"

    print(
        f"models.self_check PASSED (norm_err={(norms - 1).abs().max().item():.2e}, "
        f"causal_err={diff:.2e}, carbon3t_causal_err={cdiff:.2e})"
    )


if __name__ == "__main__":
    self_check()
