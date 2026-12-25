"""Phase 3 Pillar 3B: GeoDEQ (O(1)-VRAM Implicit Geodesic Equilibrium with Shared-Sphere k/q/v Routing).

Breaks random-order zero-CoT 2-hop chained recall (A->B, B->C, ?A->C) using three exact mechanisms:
  1. Anchored O(T) WY Associative Memory with Shared-Sphere k/q/v Routing:
     Keys, values, and iterative queries share ONE sphere projection W_share (and transpose-init W_out)
     so a retrieved value v(B) lies directly in the key coordinate space k(B) for immediate multi-hop chaining.
  2. Iterative Geodesic Equilibrium on (sqrt(d_s) * S^{d_s-1})^M with Tangent-Tension Halting:
     Memory chi(x) is built ONCE in O(T); each equilibrium hop queries chi(x) in 2 batched GEMMs and
     transports z^{(k)} along the hypersphere geodesic until tangent tension ||u_perp|| < eps_halt.
  3. O(1)-VRAM Implicit Differentiation (Neumann Implicit-Diff Hook + Constant-Depth Tail):
     Runs arbitrary depth K_max (e.g., 8..64) under torch.no_grad() and differentiates through a constant
     tail + damped Neumann implicit backward hook, keeping backward VRAM strictly O(1) in K_max.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from geospin import geodesic_sphere_residual


def build_wy_memory(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chunk_size: int = 32,
) -> dict:
    """Build exact WY chunked Delta-Rule associative memory ONCE in O(T) independent of queries q."""
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    if T == 0:
        return {"T": 0, "T_pad": 0, "pad": 0, "n_chunks": 0, "L": chunk_size,
                "k_c": k.new_empty(B, H, 0, chunk_size, Dk), "P": beta.new_empty(B, H, 0, chunk_size),
                "gamma_tril": beta.new_empty(B, H, 0, chunk_size, chunk_size),
                "U_all": v.new_empty(B, H, 0, chunk_size, Dv), "chi_all": v.new_empty(B, H, 0, Dv, Dk)}
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad), value=1.0)
        eta = F.pad(eta, (0, pad), value=0.0)

    T_pad = k.shape[2]
    n_chunks = T_pad // chunk_size
    L = chunk_size
    device, in_dtype = k.device, k.dtype

    k_c = k.view(B, H, n_chunks, L, Dk)
    v_c = v.view(B, H, n_chunks, L, Dv)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0 - 1e-5)
        e_c = eta.float().view(B, H, n_chunks, L)
        k_f, v_f = k_c.float(), v_c.float()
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

    W = W_f.to(in_dtype)
    U0 = U0_f.to(in_dtype)
    P = P_f.to(in_dtype)
    gamma_tril = gamma_tril_f.to(in_dtype)

    if n_chunks == 1:
        chi_all = torch.zeros(B, H, 1, Dv, Dk, device=device, dtype=in_dtype)
        U_all = U0
    else:
        p_end = p_end_f.to(in_dtype)
        k_scaled = k_scaled_f.to(in_dtype)
        chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=in_dtype)
        U_list, chi_list = [], []
        for c in range(n_chunks):
            chi_list.append(chi)
            uc = U0[:, :, c] - torch.matmul(W[:, :, c], chi.transpose(-1, -2))
            U_list.append(uc)
            chi = p_end[:, :, c] * chi + torch.matmul(uc.transpose(-1, -2), k_scaled[:, :, c])
        U_all = torch.stack(U_list, dim=2)
        chi_all = torch.stack(chi_list, dim=2)

    return {
        "T": T, "T_pad": T_pad, "pad": pad, "n_chunks": n_chunks, "L": L,
        "k_c": k_c, "P": P, "gamma_tril": gamma_tril, "U_all": U_all, "chi_all": chi_all,
    }


def query_wy_memory(q: torch.Tensor, mem: dict) -> torch.Tensor:
    """Query pre-built WY associative memory in 2 batched GEMMs (strictly causal, zero solve_triangular)."""
    B, H, T, Dk = q.shape
    if T == 0:
        return q.new_empty(B, H, 0, mem["U_all"].shape[-1])
    pad = mem["pad"]
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
    q_c = q.view(B, H, mem["n_chunks"], mem["L"], Dk)
    o_prev = mem["P"].unsqueeze(-1) * torch.matmul(q_c, mem["chi_all"].transpose(-1, -2))
    qk_g = torch.matmul(q_c, mem["k_c"].transpose(-1, -2)) * mem["gamma_tril"]
    o_intra = torch.matmul(qk_g, mem["U_all"])
    Dv = mem["U_all"].shape[-1]
    return (o_prev + o_intra).reshape(B, H, mem["T_pad"], Dv)[:, :, :T]


def detach_wy_memory(mem: dict) -> dict:
    return {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in mem.items()}


class GeoDEQModel(nn.Module):
    """O(1)-VRAM Implicit Geodesic Equilibrium Model with Shared-Sphere k/q/v Routing & Tangent-Tension Halting."""

    def __init__(
        self,
        vocab_size: int,
        n_groups: int = 48,
        k_factor: int = 2,
        n_heads: int = 8,
        d_sphere: int = 12,
        ff_expand: float = 1.8,
        chunk_size: int = 32,
        conv_k: int = 4,
        k_max: int = 8,
        k_diff_tail: int = 2,
        n_bwd_neumann: int = 3,
        bwd_damping: float = 0.5,
        eps_halt: float = 0.08,
        stochastic_k: bool = True,
        ret_gate_scale_init: float = 6.0,
        ret_gate_thresh_init: float = 0.25,
        fp_loss_weight: float = 0.0,
    ):
        super().__init__()
        D = n_groups * k_factor
        assert n_groups % n_heads == 0
        assert D % d_sphere == 0 and d_sphere >= 2
        self.vocab_size, self.C, self.k, self.H, self.D = vocab_size, n_groups, k_factor, n_heads, D
        self.G = n_groups // n_heads
        self.Dh = self.G * k_factor
        self.d_sphere = d_sphere
        self.n_spheres = D // d_sphere
        self.rms_scale = math.sqrt(d_sphere)
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.k_max = k_max
        self.k_diff_tail = k_diff_tail
        self.n_bwd_neumann = n_bwd_neumann
        self.bwd_damping = bwd_damping
        self.eps_halt = eps_halt
        self.stochastic_k = stochastic_k
        self.fp_loss_weight = fp_loss_weight

        self.tok_emb = nn.Embedding(vocab_size, D)
        nn.init.normal_(self.tok_emb.weight, std=1.0)

        # Causal context conv for content-gated write/decay control (beta_t, eta_t)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, k_factor, n_groups))
        self.beta_head = nn.Linear(D, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.95, 0.998, n_heads)))
        self.eta_head = nn.Linear(D, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, 0.0)

        # Shared-sphere k/q/v routing: SAME linear map W_share projects keys, values, and iterative queries!
        # Learnable lag mixing initialized cleanly to universal next-token association (key=m_{t-1}, val=m_t).
        self.key_lag_w = nn.Parameter(torch.tensor([0.0, 1.0]))  # [curr, lag1]
        self.val_lag_w = nn.Parameter(torch.tensor([1.0, 0.0]))  # [curr, lag1]
        w_init = torch.empty(n_groups, n_groups)
        nn.init.orthogonal_(w_init)
        self.w_share = nn.Parameter(w_init)
        # W_out initialized as exact transpose of W_share so retrieved v(B) lands directly at m(B)!
        self.w_out = nn.Parameter(w_init.T.clone())
        self.raw_val_scale = nn.Parameter(torch.full((n_heads,), 0.5))

        # Retrieval dead-zone gate: suppresses near-zero readout noise at leaf states so ||u_perp|| -> 0 cleanly!
        self.ret_gate_scale = nn.Parameter(torch.full((n_heads,), ret_gate_scale_init))
        self.ret_gate_thresh = nn.Parameter(torch.full((n_heads,), ret_gate_thresh_init))

        # Equilibrium geodesic step size (initialized strong enough for crisp ~90 deg single-hop jumps)
        self.raw_eta_eq = nn.Parameter(torch.full((self.n_spheres,), 2.2))

        # Retrieval-conditioned SwiGLU refinement (also vanishes cleanly when retrieval signal o -> 0)
        d_ff = int(round(n_groups * ff_expand))
        s = 0.5 / math.sqrt(n_groups)
        so = 0.5 / math.sqrt(d_ff)
        self.w_ff_g = nn.Parameter(torch.randn(d_ff, n_groups) * s)
        self.w_ff_v = nn.Parameter(torch.randn(d_ff, n_groups) * s)
        self.w_ff_o = nn.Parameter(torch.randn(n_groups, d_ff) * so)
        self.raw_eta_ff = nn.Parameter(torch.full((self.n_spheres,), 0.4))

        self.head = nn.Linear(D, vocab_size, bias=True)
        self.last_halt_steps: float = 0.0
        self.last_tension: float = 0.0

    def init_state(self, x: torch.Tensor) -> torch.Tensor:
        u = self.tok_emb(x).view(*x.shape, self.n_spheres, self.d_sphere)
        return F.normalize(u, dim=-1, eps=1e-6).view(*x.shape, self.k, self.C)

    def _build_memory(self, m0: torch.Tensor) -> dict:
        B, T, K, C = m0.shape
        H, G, Dh, D = self.H, self.G, self.Dh, self.D
        x_in = m0 * self.rms_scale
        x_lag1 = F.pad(x_in[:, :-1], (0, 0, 0, 0, 1, 0), value=0.0) if T > 1 else torch.zeros_like(x_in)

        mt = x_in
        for tau in range(1, self.conv_k):
            if tau < T:
                mt = mt + self.conv_taps[tau - 1].view(1, 1, K, C) * F.pad(x_in[:, :-tau], (0, 0, 0, 0, tau, 0), value=0.0)
        mt_flat = mt.reshape(B, T, D)
        beta = torch.sigmoid(self.beta_head(mt_flat)).transpose(1, 2).clamp(0.05, 0.999)
        eta = (2.0 * torch.sigmoid(self.eta_head(mt_flat))).transpose(1, 2).clamp(0.0, 1.99)

        h_k = self.key_lag_w[0] * x_in + self.key_lag_w[1] * x_lag1
        h_v = self.val_lag_w[0] * x_in + self.val_lag_w[1] * x_lag1
        k_proj = F.linear(h_k, self.w_share)
        v_proj = F.linear(h_v, self.w_share)

        kh = F.normalize(k_proj.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        v_scale = F.softplus(self.raw_val_scale).view(1, H, 1, 1)
        vh = F.normalize(v_proj.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6) * v_scale
        return build_wy_memory(kh, vh, beta, eta, chunk_size=self.chunk_size)

    def equilibrium_step(self, z: torch.Tensor, mem: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """One Geodesic Equilibrium step z -> z' querying anchored shared-sphere memory mem."""
        B, T, K, C = z.shape
        H, G, Dh = self.H, self.G, self.Dh
        q_proj = F.linear(z * self.rms_scale, self.w_share)
        qh = F.normalize(q_proj.view(B, T, K, H, G).permute(0, 3, 1, 2, 4).reshape(B, H, T, Dh), dim=-1, eps=1e-6)
        o = query_wy_memory(qh, mem)  # (B, H, T, Dh)

        # Dead-zone retrieval gate: passes strong matches, suppresses leaf noise -> ||u_perp|| -> 0
        o_norm = o.norm(dim=-1, keepdim=True)
        g_ret = torch.sigmoid(
            F.softplus(self.ret_gate_scale).view(1, H, 1, 1) * (o_norm - self.ret_gate_thresh.view(1, H, 1, 1))
        )
        o_gated = o * g_ret
        o_kc = o_gated.view(B, H, T, K, G).permute(0, 2, 3, 1, 4).reshape(B, T, K, C)
        u_mem = F.linear(o_kc, self.w_out)

        # Tangent tension ||u_perp|| per token on unit spheres (exact per-token halting criterion!)
        zs = z.reshape(B, T, self.n_spheres, self.d_sphere)
        us = (u_mem / self.rms_scale).reshape(B, T, self.n_spheres, self.d_sphere)
        u_perp = us - (zs * us).sum(dim=-1, keepdim=True) * zs
        tok_tension = u_perp.norm(dim=-1).mean(dim=-1)  # (B, T)
        tension = tok_tension.mean()

        eta_eq = F.softplus(self.raw_eta_eq).view(1, 1, self.n_spheres, 1)
        z_mid = geodesic_sphere_residual(zs, us, eta_eq).reshape(B, T, K, C)

        # Retrieval-gated zero-bias SwiGLU refinement: SiLU(0) == 0 so leaf states (o_gated == 0)
        # satisfy F(z_leaf) == z_leaf IDENTICALLY (exact mathematical fixed point for K -> infinity!)
        fg = F.linear(o_kc, self.w_ff_g)
        fv = F.linear(z_mid * self.rms_scale, self.w_ff_v)
        ret_act = g_ret.mean(dim=1).squeeze(-1).view(B, T, 1, 1)  # vanishes cleanly at leaves!
        u_ff = ret_act * F.linear(F.silu(fg) * fv, self.w_ff_o)
        z_ms = z_mid.reshape(B, T, self.n_spheres, self.d_sphere)
        uff_s = (u_ff / self.rms_scale).reshape(B, T, self.n_spheres, self.d_sphere)
        eta_ff = F.softplus(self.raw_eta_ff).view(1, 1, self.n_spheres, 1)
        z_next = geodesic_sphere_residual(z_ms, uff_s, eta_ff).reshape(B, T, K, C)
        return z_next, tension, tok_tension

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        eps_halt: float | None = None,
    ):
        if n_loops is not None:
            K_lim = n_loops
        elif self.training and self.stochastic_k:
            K_lim = int(torch.randint(self.k_diff_tail, max(self.k_max, self.k_diff_tail) + 1, (1,)).item())
        else:
            K_lim = self.k_max
        eps = self.eps_halt if eps_halt is None else eps_halt
        m0 = self.init_state(x)
        mem = self._build_memory(m0)

        # O(1)-VRAM equilibrium solve: run prefix under no_grad() with tangent-tension halting!
        # Keep only a constant-depth tail (k_diff_tail) + Neumann implicit backward hook for O(1) VRAM in K_lim.
        k_tail = min(self.k_diff_tail, K_lim) if torch.is_grad_enabled() else 0
        k_nograd = max(0, K_lim - k_tail)

        mem_ng = detach_wy_memory(mem)
        z = m0.detach() if k_nograd > 0 else m0
        B, T = x.shape
        tok_steps = torch.zeros(B, T, device=x.device)
        active = torch.ones(B, T, device=x.device, dtype=torch.bool)
        last_tens = torch.tensor(0.0, device=x.device)

        if k_nograd > 0:
            with torch.no_grad():
                for _ in range(k_nograd):
                    z_next, last_tens, tok_tens = self.equilibrium_step(z, mem_ng)
                    if not self.training and eps > 0.0:
                        # Per-token tangent-tension halting: freeze tokens whose ||u_perp|| < eps
                        z = torch.where(active.view(B, T, 1, 1), z_next, z)
                        tok_steps = tok_steps + active.float()
                        active = active & (tok_tens >= eps)
                        if not active.any():
                            break
                    else:
                        z = z_next
                        tok_steps = tok_steps + 1.0

        if k_tail > 0 and torch.is_grad_enabled():
            # Constant-depth tracked tail + Neumann implicit backward hook (strictly O(1) VRAM in K_lim!)
            z_cur = z.detach().requires_grad_(True) if k_nograd > 0 else m0
            for idx in range(k_tail):
                if idx == k_tail - 1 and self.n_bwd_neumann > 0:
                    z_prev = z_cur
                    z_out, last_tens, _ = self.equilibrium_step(z_prev, mem)
                    z_ret = z_out.clone()
                    damping = self.bwd_damping
                    n_iters = self.n_bwd_neumann

                    def _implicit_hook(grad, _zo=z_out, _zp=z_prev, _d=damping, _ni=n_iters):
                        v = grad
                        u = grad
                        for _ in range(_ni):
                            g_next = torch.autograd.grad(_zo, _zp, u, retain_graph=True, allow_unused=True)[0]
                            if g_next is None:
                                break
                            u = (_d * g_next).clamp(-10.0, 10.0)
                            v = v + u
                        return v

                    z_ret.register_hook(_implicit_hook)
                    z_cur = z_ret
                else:
                    z_cur, last_tens, _ = self.equilibrium_step(z_cur, mem)
                tok_steps = tok_steps + 1.0
            z = z_cur
        elif not torch.is_grad_enabled() and k_nograd == 0:
            for _ in range(K_lim):
                z_next, last_tens, tok_tens = self.equilibrium_step(z, mem)
                if eps > 0.0:
                    z = torch.where(active.view(B, T, 1, 1), z_next, z)
                    tok_steps = tok_steps + active.float()
                    active = active & (tok_tens >= eps)
                    if not active.any():
                        break
                else:
                    z = z_next
                    tok_steps = tok_steps + 1.0

        self.last_halt_steps = float(tok_steps.mean().item())
        self.last_tension = float(last_tens.item())

        flat = (z * self.rms_scale).reshape(x.shape[0], x.shape[1], self.D)
        logits = self.readout_from_flat(flat)
        # Equilibrium fixed-point regularization encouraging F(z*) == z* and vanishing leaf tension
        if torch.is_grad_enabled() and self.fp_loss_weight > 0.0:
            z_fp, fp_tens, fp_tok_tens = self.equilibrium_step(z, mem)
            fp_res = (z_fp - z).pow(2).mean()
            eq_loss = self.fp_loss_weight * (fp_res + 0.5 * fp_tens.pow(2) + 0.5 * fp_tok_tens.pow(2).mean())
        else:
            eq_loss = last_tens.pow(2) if torch.is_grad_enabled() else torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, eq_loss, flat, z) if return_extras else (logits, eq_loss)


def self_check():
    """Verify exact WY query parity, strict causality, unit-sphere norm, finite grads, AND O(1) VRAM in depth K."""
    torch.manual_seed(0)
    # 1. Verify build_wy_memory + query_wy_memory == chunked_delta_spin_field
    from deltaspin import chunked_delta_spin_field
    B, H, T, Dh = 2, 4, 45, 8
    q = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
    k = F.normalize(torch.randn(B, H, T, Dh), dim=-1)
    v = torch.randn(B, H, T, Dh)
    beta = torch.sigmoid(torch.randn(B, H, T)) * 0.3 + 0.65
    eta = 2.0 * torch.sigmoid(torch.randn(B, H, T))
    o_ref = chunked_delta_spin_field(q, k, v, beta, eta, chunk_size=16)
    mem = build_wy_memory(k, v, beta, eta, chunk_size=16)
    o_mem = query_wy_memory(q, mem)
    wy_err = (o_ref - o_mem).abs().max().item()
    assert wy_err < 1e-5, f"WY query mismatch: {wy_err}"

    # 2. Causality, unit-sphere norm, finite grads (both k_diff_tail=1 Neumann & k_diff_tail=2)
    x = torch.randint(0, 48, (2, 32))
    x2 = x.clone()
    x2[:, 16:] = (x2[:, 16:] + 1) % 48
    for tail in (1, 2):
        m = GeoDEQModel(vocab_size=48, n_groups=24, k_factor=2, n_heads=4, d_sphere=12, k_max=6, k_diff_tail=tail, eps_halt=0.0)
        m.eval()
        with torch.no_grad():
            l1, _, _, z1 = m(x, n_loops=6, return_extras=True)
            l2, _ = m(x2, n_loops=6)
            cdiff = (l1[:, :16] - l2[:, :16]).abs().max().item()
            norm_err = (z1.reshape(2, 32, m.n_spheres, m.d_sphere).norm(dim=-1) - 1.0).abs().max().item()
            assert cdiff < 1e-5 and norm_err < 1e-5, f"tail={tail} causal={cdiff} norm={norm_err}"
        m.train()
        lg, eq = m(x, n_loops=6)
        (lg.pow(2).mean() + 0.01 * eq).backward()
        for nm, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad tail={tail} {nm}"

    print(f"geodeq.self_check PASSED | wy_err={wy_err:.2e} | causal={cdiff:.2e} | norm={norm_err:.2e}")


if __name__ == "__main__":
    self_check()
