"""Phase 5 Pillar 5.3A: Anchor-Once Equilibrium-LM (O(1)-VRAM Test-Time Scaling in a Real Byte LM).

Stacks a clean linear-time front-end (TrueDense-k1 blocks) beneath an Anchor-Once WY Equilibrium Core:
  1. Builds WY associative memory mem = build_wy_memory(k, v, beta, eta) ONCE per sequence in O(T).
  2. Iterates Krasnoselskii-Mann damped equilibrium hops:
       z^{(k+1)} = (1 - lam) * z^{(k)} + lam * Phi(z^{(k)}, mem),   lam in (0, 0.5]
     where Phi queries mem via Q(RMSNorm(z)) and refines via a SwiGLU block.
  3. Trains with O(1) backward VRAM in K via no_grad prefix + constant k_diff_tail=2 + damped
     Neumann implicit backward hook, plus fixed-point residual penalty ||Phi(z*, mem) - z*||^2.
  4. At eval, supports both fixed-K and per-token residual halting:
       ||z^{(k+1)} - z^{(k)}||_rms / (||z^{(k)}||_rms + 1e-6) < eps_halt.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_v7_audit import CleanKroneckerBlock
from geodeq import build_wy_memory, detach_wy_memory, query_wy_memory
from models import RMSNorm


class EquilibriumCoreBlock(nn.Module):
    """Anchor-Once WY Equilibrium Core with Krasnoselskii-Mann damping and O(1)-VRAM implicit diff."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        ff_expand: float = 1.60,
        chunk_size: int = 64,
        conv_k: int = 4,
        k_max: int = 4,
        k_diff_tail: int = 2,
        n_bwd_neumann: int = 3,
        bwd_damping: float = 0.5,
        eps_halt: float = 0.03,
        stochastic_k: bool = True,
        fp_loss_weight: float = 0.05,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.k_max = k_max
        self.k_diff_tail = k_diff_tail
        self.n_bwd_neumann = n_bwd_neumann
        self.bwd_damping = bwd_damping
        self.eps_halt = eps_halt
        self.stochastic_k = stochastic_k
        self.fp_loss_weight = fp_loss_weight
        self.use_lag1 = use_lag1

        # Build anchored KV memory ONCE from front-end state h0
        self.n_mem = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        self.w_kv = nn.Parameter(torch.randn(2 * d_model, d_model) * s)
        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.70, 0.996, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.5)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))

        # Weight-tied equilibrium step Phi(z, mem)
        self.n_q = RMSNorm(d_model)
        self.w_q = nn.Parameter(torch.randn(d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)

        self.n_ff = RMSNorm(d_model)
        d_ff = int(round(d_model * ff_expand))
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

        # Anchor injection gate keeps z grounded to h0 across arbitrary test-time depth K -> infinity
        self.raw_anchor_alpha = nn.Parameter(torch.tensor(-1.5))
        # Krasnoselskii-Mann damping: lam = 0.5 * sigmoid(raw_lam) in (0, 0.5]
        self.raw_lam = nn.Parameter(torch.tensor(0.8))

        self.last_halt_steps: float = 0.0
        self.last_residual: float = 0.0

    def _build_memory(self, h0: torch.Tensor):
        B, T, D = h0.shape
        H, Dh = self.H, self.Dh
        hn = self.n_mem(h0)
        ht = hn
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(hn[:, :-tau], (0, 0, tau, 0), value=0.0)
        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.0, 1.99)
        k_raw, v_raw = F.linear(ht, self.w_kv).chunk(2, dim=-1)
        kh = F.normalize(k_raw.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v_raw.view(B, T, H, Dh).transpose(1, 2)
        mem = build_wy_memory(kh, vh, beta, eta, chunk_size=self.chunk_size)
        lag1 = F.linear(F.pad(hn[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1) if (self.use_lag1 and T > 1) else torch.zeros_like(h0)
        return mem, lag1

    def _phi(self, z: torch.Tensor, h0: torch.Tensor, mem: dict, lag1: torch.Tensor) -> torch.Tensor:
        B, T, D = z.shape
        H, Dh = self.H, self.Dh
        q_raw = F.linear(self.n_q(z), self.w_q)
        qh = F.normalize(q_raw.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        o = query_wy_memory(qh, mem).transpose(1, 2).reshape(B, T, D)
        alpha = torch.sigmoid(self.raw_anchor_alpha)
        z_mid = (1.0 - alpha) * z + alpha * h0 + F.linear(o, self.w_o) + lag1
        g, val = F.linear(self.n_ff(z_mid), self.w_gv).chunk(2, dim=-1)
        return z_mid + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

    def _km_step(self, z: torch.Tensor, h0: torch.Tensor, mem: dict, lag1: torch.Tensor):
        lam = 0.5 * torch.sigmoid(self.raw_lam)
        phi_z = self._phi(z, h0, mem, lag1)
        z_next = (1.0 - lam) * z + lam * phi_z
        diff = phi_z - z
        # Relative per-token residual for scale-free halting
        tok_rel = diff.pow(2).mean(dim=-1).sqrt() / (z.pow(2).mean(dim=-1).sqrt() + 1e-6)
        return z_next, diff, tok_rel

    def forward(
        self,
        h0: torch.Tensor,
        n_loops: int | None = None,
        eps_halt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h0.shape
        if T == 0:
            return h0, h0.new_tensor(0.0)

        if n_loops is not None:
            K_lim = n_loops
        elif self.training and self.stochastic_k:
            K_lim = int(torch.randint(1, self.k_max + 1, (1,)).item())
        else:
            K_lim = self.k_max
        eps = self.eps_halt if eps_halt is None else eps_halt

        mem, lag1 = self._build_memory(h0)
        k_tail = min(self.k_diff_tail, K_lim) if torch.is_grad_enabled() else 0
        k_nograd = max(0, K_lim - k_tail)

        tok_steps = torch.zeros(B, T, device=h0.device)
        active = torch.ones(B, T, device=h0.device, dtype=torch.bool)
        last_rel = h0.new_tensor(0.0)
        z = h0.detach() if k_nograd > 0 else h0

        if k_nograd > 0:
            mem_ng = detach_wy_memory(mem)
            h0_ng = h0.detach()
            lag1_ng = lag1.detach()
            with torch.no_grad():
                for _ in range(k_nograd):
                    z_next, _, tok_rel = self._km_step(z, h0_ng, mem_ng, lag1_ng)
                    last_rel = tok_rel.mean()
                    if not self.training and eps > 0.0:
                        z = torch.where(active.unsqueeze(-1), z_next, z)
                        tok_steps = tok_steps + active.float()
                        active = active & (tok_rel >= eps)
                        if not active.any():
                            break
                    else:
                        z = z_next
                        tok_steps = tok_steps + 1.0

        if k_tail > 0 and torch.is_grad_enabled():
            z_cur = z.detach().requires_grad_(True) if k_nograd > 0 else h0
            for idx in range(k_tail):
                if idx == k_tail - 1 and self.n_bwd_neumann > 0:
                    z_prev = z_cur
                    z_out, _, tok_rel = self._km_step(z_prev, h0, mem, lag1)
                    last_rel = tok_rel.mean()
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
                    z_cur, _, tok_rel = self._km_step(z_cur, h0, mem, lag1)
                    last_rel = tok_rel.mean()
                tok_steps = tok_steps + 1.0
            z = z_cur
        elif not torch.is_grad_enabled() and k_nograd == 0:
            for _ in range(K_lim):
                z_next, _, tok_rel = self._km_step(z, h0, mem, lag1)
                last_rel = tok_rel.mean()
                if eps > 0.0:
                    z = torch.where(active.unsqueeze(-1), z_next, z)
                    tok_steps = tok_steps + active.float()
                    active = active & (tok_rel >= eps)
                    if not active.any():
                        break
                else:
                    z = z_next
                    tok_steps = tok_steps + 1.0

        self.last_halt_steps = float(tok_steps.mean().item())
        self.last_residual = float(last_rel.item())

        if torch.is_grad_enabled() and self.fp_loss_weight > 0.0:
            _, fp_diff, _ = self._km_step(z, h0, mem, lag1)
            eq_loss = self.fp_loss_weight * fp_diff.pow(2).mean()
        else:
            eq_loss = h0.new_tensor(0.0)
        return z, eq_loss


class EquilibriumLM(nn.Module):
    """TrueDense-k1 front-end + Anchor-Once O(1)-VRAM WY Equilibrium Core."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 368,
        n_heads: int = 8,
        n_front: int = 4,
        ff_expand: float = 1.60,
        chunk_size: int = 64,
        conv_k: int = 4,
        k_max: int = 4,
        k_diff_tail: int = 2,
        n_bwd_neumann: int = 3,
        bwd_damping: float = 0.5,
        eps_halt: float = 0.03,
        stochastic_k: bool = True,
        fp_loss_weight: float = 0.05,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_front = n_front

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.front = nn.ModuleList(
            [
                CleanKroneckerBlock(
                    n_groups=d_model, k_factor=1, n_heads=n_heads, ff_expand=ff_expand,
                    chunk_size=chunk_size, conv_k=conv_k, use_lag1=use_lag1, silu_conv=False,
                )
                for _ in range(n_front)
            ]
        )
        self.eq_core = EquilibriumCoreBlock(
            d_model=d_model, n_heads=n_heads, ff_expand=ff_expand, chunk_size=chunk_size,
            conv_k=conv_k, k_max=k_max, k_diff_tail=k_diff_tail, n_bwd_neumann=n_bwd_neumann,
            bwd_damping=bwd_damping, eps_halt=eps_halt, stochastic_k=stochastic_k,
            fp_loss_weight=fp_loss_weight, use_lag1=use_lag1,
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    @property
    def last_halt_steps(self) -> float:
        return self.eq_core.last_halt_steps

    @property
    def last_residual(self) -> float:
        return self.eq_core.last_residual

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
        return_extras: bool = False,
        eps_halt: float | None = None,
    ):
        h = self.tok_emb(x)
        for blk in self.front:
            h = blk(h)
        h, eq_loss = self.eq_core(h, n_loops=n_loops, eps_halt=eps_halt)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        return (logits, eq_loss, out, h) if return_extras else (logits, eq_loss)


def self_check() -> None:
    torch.manual_seed(0)
    m = EquilibriumLM(vocab_size=32, d_model=32, n_heads=4, n_front=2, ff_expand=1.5, chunk_size=16, k_max=4, eps_halt=0.0)
    m.eval()
    with torch.no_grad():
        for T in (0, 1, 2, 3, 25):
            xt = torch.randint(0, 32, (2, T))
            lt, _ = m(xt, n_loops=4)
            assert lt.shape == (2, T, 32) and (T == 0 or torch.isfinite(lt).all())
        x = torch.randint(0, 32, (2, 24))
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 32
        l1, _ = m(x, n_loops=4)
        l2, _ = m(x2, n_loops=4)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"EquilibriumLM causality leak: {cdiff}"

    m.train()
    lg, eq = m(x, n_loops=4)
    (lg.pow(2).mean() + eq).backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad EquilibriumLM.{nm}"

    vram_str = "CPU"
    if torch.cuda.is_available():
        vrams = {}
        for kv in (2, 16, 32):
            mv = EquilibriumLM(vocab_size=32, d_model=64, n_heads=4, n_front=2, ff_expand=1.5, chunk_size=32, k_max=kv, stochastic_k=False, eps_halt=0.0).cuda()
            mv.train()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            xv = torch.randint(0, 32, (8, 64), device="cuda")
            lv, ev = mv(xv, n_loops=kv)
            (lv.pow(2).mean() + ev).backward()
            vrams[kv] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            del mv, xv, lv, ev
            torch.cuda.empty_cache()
        diff_mb = abs(vrams[32] - vrams[2])
        assert diff_mb < 2.0, f"EquilibriumLM VRAM grew with K: {vrams}"
        vram_str = f"K2={vrams[2]}MB K16={vrams[16]}MB K32={vrams[32]}MB (d={diff_mb:.2f}MB)"

    print(f"equilibrium_lm.self_check PASSED | causal={cdiff:.2e} | vram={vram_str}")


if __name__ == "__main__":
    self_check()
