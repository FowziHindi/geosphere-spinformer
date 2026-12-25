"""Phase 3 Pillar 4: Geodesic-Tension Dynamic Patching (Byte -> Concept) with Zero BPE Vocab Tax.

Architecture:
  1. Tiny (~0.5M) Causal Byte Encoder (GeoSphere-k2): processes raw UTF-8 bytes causally and
     emits both byte-level sphere states m_enc[t] and intrinsic geometric surprise = tangent tension
     tau[t] = mean ||u_perp[t]||_2 across spheres.
  2. Strictly Causal Tension-Spike Boundary Router: compares tau[t] against a strictly causal EMA
     of recent tension + learned projection to emit boundary probability p_b[t] in (0, 1).
     Triggers concept boundaries causally (with max_patch_len cap) and trains with ratio balancing.
  3. Deep Concept Core (GeoSphere-k2): runs ONLY on the variable-length compressed concept sequence
     (P ~ T / R, saving ~3-4x FLOPs/byte) with zero BPE embedding/head parameter tax.
  4. Strictly Causal Unpack & Tiny Byte Decoder (GeoSphere-k2): each byte t receives the most recent
     completed concept y_{p(t)} (boundary_pos <= t, guaranteed causal_err == 0.0) modulated by a
     straight-through routing confidence weight, then predicts next byte x_{t+1}.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from geospin import GeoSphereBlock, geodesic_sphere_residual


def causal_ema_1d(x: torch.Tensor, decay: float = 0.85) -> torch.Tensor:
    """Strictly causal 1D exponential moving average along time dim=1 for (B, T) tensor."""
    B, T = x.shape
    if T == 0:
        return x.clone()
    t = torch.arange(T, device=x.device, dtype=torch.float32)
    # Causal kernel k[d] = (1 - decay) * decay^d
    k = (1.0 - decay) * (decay ** t)
    # Use direct conv1d for clean exact causality
    k_rev = k.flip(0).view(1, 1, T)
    x_pad = F.pad(x.float().unsqueeze(1), (T - 1, 0), value=0.0)
    y = F.conv1d(x_pad, k_rev).squeeze(1)
    # Normalize startup bias so t=0..small doesn't look artificially low
    norm = (1.0 - decay ** (t + 1.0)).clamp_min(1e-5)
    return (y / norm).to(x.dtype)


class GeoSphereTensionBlock(GeoSphereBlock):
    """GeoSphereBlock that also returns per-token geodesic tangent tension ||u_perp||_2."""

    def forward_with_tension(self, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, K, C = m.shape
        H, G, Dh, D = self.H, self.G, self.Dh, self.D
        x_in = m * self.rms_scale
        mt = x_in
        for tau in range(1, self.conv_k):
            if tau < T:
                mt = mt + self.conv_taps[tau - 1].view(1, 1, K, C) * F.pad(x_in[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
        mt_flat = mt.reshape(B, T, D)
        beta = torch.sigmoid(self.beta_head(mt_flat)).transpose(1, 2).clamp(0.05, 0.999)
        eta = (2.0 * torch.sigmoid(self.eta_head(mt_flat))).transpose(1, 2).clamp(0.01, 1.99)
        q, k, v = F.linear(mt, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        vh = v.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh)

        from deltaspin import chunked_delta_spin_field
        o = chunked_delta_spin_field(qh, kh, vh, beta, eta, chunk_size=self.chunk_size)
        o = o.view(B, H, T, K, G).permute(0, 2, 3, 1, 4).reshape(B, T, K, C)
        u1 = F.linear(o, self.w_o)
        if self.use_lag1 and T > 1:
            u1 = u1 + F.linear(F.pad(x_in[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0), self.w_lag1)

        # Measure intrinsic tangent tension ||u_perp|| on unit spheres BEFORE geodesic step
        ms = m.reshape(B, T, self.n_spheres, self.d_sphere)
        us = (u1 / self.rms_scale).reshape(B, T, self.n_spheres, self.d_sphere)
        u_perp = us - (ms * us).sum(dim=-1, keepdim=True) * ms
        tension = u_perp.norm(dim=-1).mean(dim=-1)  # (B, T)

        eta_h = F.softplus(self.raw_eta_hop).view(1, 1, self.n_spheres, 1)
        m = geodesic_sphere_residual(ms, us, eta_h).reshape(B, T, K, C)

        g, val = F.linear(m * self.rms_scale, self.w_gv).chunk(2, dim=-1)
        u2 = F.linear(F.silu(g + self.ff_bias.view(1, 1, K, -1)) * val, self.w_ff_o)
        m = self._geo_step(m, u2 / self.rms_scale, self.raw_eta_ffn)
        return m, tension


class GeoPatchModel(nn.Module):
    """Geodesic-Tension Dynamic Patching (Byte -> Concept -> Byte) with Zero Norm, Zero RoPE, Zero BPE Tax."""

    def __init__(
        self,
        vocab_size: int = 256,
        # Tiny byte encoder/decoder (~0.5M total)
        byte_groups: int = 96,
        byte_k: int = 2,
        byte_heads: int = 8,
        byte_dsphere: int = 16,
        byte_enc_layers: int = 2,
        byte_dec_layers: int = 1,
        byte_ff: float = 1.6,
        # Deep concept core (~2.5M)
        core_groups: int = 224,
        core_k: int = 2,
        core_heads: int = 8,
        core_dsphere: int = 16,
        core_layers: int = 6,
        core_ff: float = 1.8,
        # Dynamic patching config
        target_ratio: float = 3.5,
        max_patch_len: int = 8,
        chunk_size: int = 32,
        ratio_loss_weight: float = 0.25,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.Db = byte_groups * byte_k
        self.Dc = core_groups * core_k
        self.byte_k, self.byte_C = byte_k, byte_groups
        self.core_k, self.core_C = core_k, core_groups
        self.byte_ds, self.byte_ns = byte_dsphere, self.Db // byte_dsphere
        self.core_ds, self.core_ns = core_dsphere, self.Dc // core_dsphere
        self.byte_rms = math.sqrt(byte_dsphere)
        self.core_rms = math.sqrt(core_dsphere)
        self.target_ratio = target_ratio
        self.max_patch_len = max_patch_len
        self.ratio_loss_weight = ratio_loss_weight

        self.tok_emb = nn.Embedding(vocab_size, self.Db)
        nn.init.normal_(self.tok_emb.weight, std=1.0)

        self.byte_enc = nn.ModuleList(
            [
                GeoSphereTensionBlock(byte_groups, byte_k, byte_heads, byte_dsphere, byte_ff, chunk_size=chunk_size)
                for _ in range(byte_enc_layers)
            ]
        )

        # Causal tangent-tension boundary router (z-scored causal spikes + STE ratio control)
        self.tension_scale = nn.Parameter(torch.tensor(1.5))
        self.tension_bias = nn.Parameter(torch.tensor(0.0))
        self.router_proj = nn.Linear(self.Db, 1, bias=False)
        nn.init.normal_(self.router_proj.weight, std=0.1 / math.sqrt(self.Db))

        # Byte <-> Concept sphere bridges
        self.up_proj = nn.Linear(self.Db, self.Dc, bias=False)
        self.down_proj = nn.Linear(self.Dc, self.Db, bias=False)
        nn.init.normal_(self.up_proj.weight, std=0.5 / math.sqrt(self.Db))
        nn.init.normal_(self.down_proj.weight, std=0.5 / math.sqrt(self.Dc))
        self.raw_eta_merge = nn.Parameter(torch.full((self.byte_ns,), 0.6))

        self.core_blocks = nn.ModuleList(
            [
                GeoSphereBlock(core_groups, core_k, core_heads, core_dsphere, core_ff, chunk_size=chunk_size)
                for _ in range(core_layers)
            ]
        )
        self.byte_dec = nn.ModuleList(
            [
                GeoSphereBlock(byte_groups, byte_k, byte_heads, byte_dsphere, byte_ff, chunk_size=chunk_size)
                for _ in range(byte_dec_layers)
            ]
        )
        self.head = nn.Linear(self.Db, vocab_size, bias=True)
        self.last_mean_ratio: float = target_ratio

    def _to_byte_spheres(self, u: torch.Tensor) -> torch.Tensor:
        return F.normalize(u.view(*u.shape[:-1], self.byte_ns, self.byte_ds), dim=-1, eps=1e-6).view(
            *u.shape[:-1], self.byte_k, self.byte_C
        )

    def _to_core_spheres(self, u: torch.Tensor) -> torch.Tensor:
        return F.normalize(u.view(*u.shape[:-1], self.core_ns, self.core_ds), dim=-1, eps=1e-6).view(
            *u.shape[:-1], self.core_k, self.core_C
        )

    def _select_causal_boundaries(self, p_b: torch.Tensor) -> torch.Tensor:
        """Strictly causal boundary mask (B, T) bool: fires at t=0, on p_b > 0.5, or after max_patch_len bytes."""
        B, T = p_b.shape
        # Fast causal rule: t=0 always fires; otherwise fire if p_b > 0.5 or distance since last boundary >= max_patch_len
        hard = p_b > 0.5
        if self.max_patch_len >= T:
            mask = hard.clone()
            mask[:, 0] = True
            return mask
        # Lightweight vectorized-over-B scan over T (pure boolean ops on CPU/GPU)
        mask = torch.zeros(B, T, device=p_b.device, dtype=torch.bool)
        mask[:, 0] = True
        run = torch.zeros(B, device=p_b.device, dtype=torch.long)
        for t in range(1, T):
            run = run + 1
            fire = hard[:, t] | (run >= self.max_patch_len)
            mask[:, t] = fire
            run = torch.where(fire, torch.zeros_like(run), run)
        return mask

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False):
        B, T = x.shape
        m = self._to_byte_spheres(self.tok_emb(x))
        if T == 0:
            flat = m.new_empty(B, 0, self.Db)
            logits = self.readout_from_flat(flat)
            zero = logits.new_tensor(0.0)
            return (logits, zero, flat, m) if return_extras else (logits, zero)

        # 1. Tiny causal byte encoder + strictly causal z-scored tangent-tension spikes
        tensions = []
        for blk in self.byte_enc:
            m, tens = blk.forward_with_tension(m)
            tensions.append(tens)
        tau = sum(tensions) / len(tensions)  # (B, T) strictly causal!
        tau_mean = causal_ema_1d(tau, decay=0.88)
        tau_var = causal_ema_1d((tau - tau_mean).pow(2), decay=0.88)
        tau_z = (tau - tau_mean) / (tau_var.clamp_min(1e-6).sqrt() + 1e-3)  # O(1) causal surprise spike!

        m_flat = (m * self.byte_rms).reshape(B, T, self.Db)
        route_logit = self.tension_scale * tau_z + self.router_proj(m_flat).squeeze(-1) + self.tension_bias
        p_b = torch.sigmoid(route_logit)  # (B, T)

        # 2. Strictly causal dynamic boundary selection
        is_b = self._select_causal_boundaries(p_b.detach())  # (B, T) bool, is_b[:, 0] == True
        counts = is_b.sum(dim=1)  # (B,)
        P_max = int(counts.max().item())
        self.last_mean_ratio = float(T * B) / max(float(counts.sum().item()), 1.0)

        # Gather selected concept states into padded (B, P_max, Db) strictly preserving causal order
        patch_id = is_b.long().cumsum(dim=1) - 1  # (B, T) in [0, P_b - 1], monotonically non-decreasing!
        c_in = m_flat.new_zeros(B, P_max, self.Db)
        c_conf = p_b.new_ones(B, P_max)
        b_idx, t_idx = torch.nonzero(is_b, as_tuple=True)
        p_idx = patch_id[b_idx, t_idx]
        c_in[b_idx, p_idx] = m_flat[b_idx, t_idx]
        c_conf[b_idx, p_idx] = p_b[b_idx, t_idx]

        # 3. Deep Concept Core (runs ONLY on compressed P_max ~ T / R concepts!)
        mc = self._to_core_spheres(self.up_proj(c_in))
        for blk in self.core_blocks:
            mc = blk(mc)
        yc = self.down_proj((mc * self.core_rms).reshape(B, P_max, self.Dc))  # (B, P_max, Db)
        # Straight-through confidence scaling: forward weight ~ 1.0 on chosen concepts, backward trains p_b!
        yc_weighted = yc * (1.0 + c_conf - c_conf.detach()).unsqueeze(-1)

        # 4. Strictly causal unpack back to every byte t using patch_id[b, t] (boundary_pos <= t ALWAYS!)
        gather_idx = patch_id.unsqueeze(-1).expand(B, T, self.Db)
        y_byte = torch.gather(yc_weighted, dim=1, index=gather_idx)  # (B, T, Db)

        # Geodesic merge into byte sphere state + tiny causal byte decoder
        ms = m.reshape(B, T, self.byte_ns, self.byte_ds)
        us = (y_byte / self.byte_rms).reshape(B, T, self.byte_ns, self.byte_ds)
        eta_m = F.softplus(self.raw_eta_merge).view(1, 1, self.byte_ns, 1)
        m = geodesic_sphere_residual(ms, us, eta_m).reshape(B, T, self.byte_k, self.byte_C)

        for blk in self.byte_dec:
            m = blk(m)

        flat = (m * self.byte_rms).reshape(B, T, self.Db)
        logits = self.readout_from_flat(flat)

        # STE ratio load-balancing loss on ACTUAL firing rate (prevents sub-threshold collapse to max_patch_len!)
        target_rate = 1.0 / self.target_ratio
        if T > 1:
            is_b_ste = (is_b[:, 1:].float() - p_b[:, 1:]).detach() + p_b[:, 1:]
            ratio_loss = self.ratio_loss_weight * (is_b_ste.mean() - target_rate).pow(2)
        else:
            ratio_loss = logits.new_tensor(0.0)
        return (logits, ratio_loss, flat, m) if return_extras else (logits, ratio_loss)


def self_check():
    """Verify strict causality (0.0 leak through tension router + concept core!), unit spheres, finite grads."""
    torch.manual_seed(0)
    m = GeoPatchModel(
        vocab_size=256,
        byte_groups=32, byte_k=2, byte_heads=4, byte_dsphere=8, byte_enc_layers=2, byte_dec_layers=1, byte_ff=1.5,
        core_groups=64, core_k=2, core_heads=4, core_dsphere=16, core_layers=2, core_ff=1.5,
        target_ratio=3.5, max_patch_len=6, chunk_size=16,
    )
    for blk in list(m.byte_enc) + list(m.core_blocks) + list(m.byte_dec):
        blk.conv_taps.data.normal_(std=0.1)
    m.eval()

    x = torch.randint(0, 256, (2, 40))
    x2 = x.clone()
    x2[:, 20:] = (x2[:, 20:] + 7) % 256
    with torch.no_grad():
        l1, _, flat1, m1 = m(x, return_extras=True)
        l2, _ = m(x2)
        cdiff = (l1[:, :20] - l2[:, :20]).abs().max().item()
        norm_err = (m1.reshape(2, 40, m.byte_ns, m.byte_ds).norm(dim=-1) - 1.0).abs().max().item()
        assert cdiff < 1e-5, f"GeoPatch causality leak: {cdiff}"
        assert norm_err < 1e-5, f"GeoPatch sphere norm drift: {norm_err}"

    m.train()
    lg, rloss = m(x)
    (lg.pow(2).mean() + rloss).backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on GeoPatch.{nm}"

    print(
        f"geopatch.self_check PASSED | causal={cdiff:.2e} | norm={norm_err:.2e} | "
        f"mean_ratio={m.last_mean_ratio:.2f} B/concept"
    )


if __name__ == "__main__":
    self_check()
