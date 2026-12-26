"""Phase 8 Pillar 8A: Hindsight-Distilled Episodic Utility.

Attacks the Aleatoric-vs-Episodic Surprise Schism exposed by Phase 7C.2: raw WY innovation
||u_t||_2 spikes on both reusable needles and unpredictable noise, hurting real prose (8.2M
8x=1.0399 vs TD384 1.0304).

During TRAINING only, a detached counterfactual hindsight teacher computes each candidate token's
exact future cross-chunk retrieval mass a*_j = sum_{t > j} alpha_{t -> j} and distills it via KL
into a strictly causal write-utility estimator u_hat(h_t, log ||u_t||_2). At evaluation/streaming
time, zero future tokens are accessed — only the causal estimator scores tokens.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm
from triton_wy import extract_u_tokens, triton_wy_build_state, triton_wy_readout


class HindsightEpisodicBlock(nn.Module):
    """TrueDense-k1 block with causal hindsight-distilled episodic bank + key-supersession."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 512,
        chunk_size: int = 64,
        conv_k: int = 4,
        use_episodic: bool = True,
        ep_chunk: int = 16,
        ep_k_slots: int = 2,
        routing_mode: str = "hindsight_learned",
        distill_temp: float = 0.25,
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert 1 <= ep_k_slots <= ep_chunk
        assert routing_mode in ("hindsight_learned", "wy_surprise", "random")
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.d_ff = d_ff
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.use_episodic = use_episodic
        self.ep_chunk = ep_chunk
        self.ep_k_slots = ep_k_slots
        self.routing_mode = routing_mode
        self.distill_temp = distill_temp
        self.use_lag1 = use_lag1

        self.last_top_recall_learned: float | None = None
        self.last_top_recall_raw: float | None = None
        self.last_top_recall_rand: float | None = None

        self.n1 = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        self.w_qkv = nn.Parameter(torch.randn(3 * d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)
        if use_lag1:
            self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))
        else:
            self.register_parameter("w_lag1", None)

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        if use_episodic:
            self.raw_ep_scale = nn.Parameter(torch.full((n_heads,), 2.0))
            self.null_logit = nn.Parameter(torch.full((n_heads,), 0.5))
            self.raw_ep_gate = nn.Parameter(torch.tensor(0.0))
            self.raw_alpha_ow = nn.Parameter(torch.tensor(4.0))
            self.raw_ow_temp = nn.Parameter(torch.tensor(6.0))
            self.ow_thresh = nn.Parameter(torch.tensor(0.75))
            self.w_ep_k = nn.Parameter(torch.eye(d_model) + 0.02 * torch.randn(d_model, d_model) * s)
            self.w_ep_q = nn.Parameter(torch.eye(d_model) + 0.02 * torch.randn(d_model, d_model) * s)

            # Strictly causal write-utility estimator: u_hat(ht, log ||u_t||_2) + alpha * raw_innov
            self.util_w1 = nn.Parameter(torch.randn(64, d_model + n_heads) * (0.5 / math.sqrt(d_model + n_heads)))
            self.util_b1 = nn.Parameter(torch.zeros(64))
            self.util_w2 = nn.Parameter(torch.randn(1, 64) * 1e-3)
            self.util_b2 = nn.Parameter(torch.zeros(1))
            self.alpha_innov = nn.Parameter(torch.tensor(1.0))
        else:
            for nm in (
                "raw_ep_scale", "null_logit", "raw_ep_gate", "raw_alpha_ow",
                "raw_ow_temp", "ow_thresh", "w_ep_k", "w_ep_q",
                "util_w1", "util_b1", "util_w2", "util_b2", "alpha_innov",
            ):
                self.register_parameter(nm, None)

        self.n2 = RMSNorm(d_model)
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def _ow_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.sigmoid(self.raw_alpha_ow), F.softplus(self.raw_ow_temp) + 6.0, self.ow_thresh

    def _compute_log_surv(self, K_ep: torch.Tensor, n_ep_chunks: int) -> torch.Tensor:
        B, H, M, _ = K_ep.shape
        device = K_ep.device
        ks = self.ep_k_slots
        with torch.amp.autocast(device_type=device.type, enabled=False):
            Kf = K_ep.float()
            sim = torch.matmul(Kf, Kf.transpose(-1, -2))
            alpha_ow, ow_temp, ow_thresh = self._ow_params()
            ow = alpha_ow.float() * torch.sigmoid(ow_temp.float() * (sim - ow_thresh.float()))
            strict_upper = torch.triu(torch.ones(M, M, device=device, dtype=torch.bool), diagonal=1)
            log_step = torch.where(strict_upper, torch.log((1.0 - ow).clamp_min(1e-6)), torch.zeros_like(ow))
            log_by_chunk = log_step.view(B, H, M, n_ep_chunks, ks).sum(dim=-1)
            return torch.cumsum(log_by_chunk, dim=-1)

    def _causal_utility(self, ht: torch.Tensor, u_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (route_score_learned (B, T), raw_innov (B, T)) using ONLY causal current-token inputs."""
        u_h = u_tok.detach().float().norm(dim=-1).transpose(1, 2)  # (B, T, H)
        log_uh = torch.log(u_h + 1e-4).to(ht.dtype)
        util_in = torch.cat([ht, log_uh], dim=-1)
        h_u = F.silu(F.linear(util_in, self.util_w1, self.util_b1))
        u_hat = F.linear(h_u, self.util_w2, self.util_b2).squeeze(-1).float()
        raw_innov = torch.log(u_h.mean(dim=-1) + 1e-4)
        route_score = u_hat + self.alpha_innov.float() * raw_innov
        return route_score, raw_innov

    @torch.no_grad()
    def _topk_recall(self, scores_c: torch.Tensor, teacher_c: torch.Tensor, ks: int) -> float:
        _, idx_s = torch.topk(scores_c, k=ks, dim=-1, sorted=False)
        _, idx_t = torch.topk(teacher_c, k=ks, dim=-1, sorted=False)
        # Count overlap per chunk
        hit = (idx_s.unsqueeze(-1) == idx_t.unsqueeze(-2)).any(dim=-1).float()
        return round(100.0 * hit.mean().item(), 2)

    def _episodic_read(
        self,
        ht: torch.Tensor,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        vh: torch.Tensor,
        u_tok: torch.Tensor,
        compute_aux: bool,
        compute_recall_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = q_raw.shape
        H, Dh = self.H, self.Dh
        ec, ks = self.ep_chunk, self.ep_k_slots
        n_full = T // ec
        zero_aux = q_raw.new_tensor(0.0, dtype=torch.float32)
        if n_full == 0:
            return torch.zeros(B, H, T, Dh, device=q_raw.device, dtype=vh.dtype), zero_aux

        q_ep = F.normalize(F.linear(q_raw, self.w_ep_q).view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        k_ep_all = F.normalize(F.linear(k_raw, self.w_ep_k).view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)

        T_full = n_full * ec
        route_learned, raw_innov = self._causal_utility(ht[:, :T_full], u_tok[:, :, :T_full])

        if self.routing_mode == "hindsight_learned":
            surp = route_learned.detach()
        elif self.routing_mode == "wy_surprise":
            surp = raw_innov.detach()
        else:
            surp = torch.rand(B, T_full, device=q_raw.device, dtype=torch.float32)

        aux_loss = zero_aux
        if (compute_aux or compute_recall_stats) and n_full >= 2:
            with torch.no_grad():
                ep_scale_d = (F.softplus(self.raw_ep_scale.detach()) + 4.0).float().view(1, H, 1, 1)
                nl_d = self.null_logit.detach().float().view(1, H, 1, 1)
                dots_all = ep_scale_d * torch.matmul(
                    q_ep.detach().float(), k_ep_all[:, :, :T_full].detach().float().transpose(-1, -2)
                )  # (B, H, T, T_full)
                q_cid = (torch.arange(T, device=q_raw.device) // ec).view(1, 1, T, 1)
                k_cid = (torch.arange(T_full, device=q_raw.device) // ec).view(1, 1, 1, T_full)
                allowed = k_cid < q_cid
                dots_m = dots_all.masked_fill(~allowed, -1e9)
                attn_all = torch.softmax(torch.cat([dots_m, nl_d.expand(B, H, T, 1)], dim=-1), dim=-1)[..., :-1]
                # Exact future cross-chunk retrieval mass per candidate token j
                mass = attn_all.sum(dim=-2).mean(dim=1)  # (B, T_full)
                T_dist = (n_full - 1) * ec
                mass_c = mass[:, :T_dist].view(B, n_full - 1, ec)
                std_c = mass_c.std(dim=-1, keepdim=True).clamp_min(1e-4)
                p_teacher = torch.softmax(mass_c / (std_c * self.distill_temp), dim=-1)

            if compute_aux:
                log_p_s = torch.log_softmax(route_learned[:, :T_dist].view(B, n_full - 1, ec), dim=-1)
                aux_loss = (p_teacher * (torch.log(p_teacher.clamp_min(1e-8)) - log_p_s)).sum(dim=-1).mean()
            if compute_recall_stats:
                self.last_top_recall_learned = self._topk_recall(route_learned[:, :T_dist].view(B, n_full - 1, ec), mass_c, ks)
                self.last_top_recall_raw = self._topk_recall(raw_innov[:, :T_dist].view(B, n_full - 1, ec), mass_c, ks)
                self.last_top_recall_rand = self._topk_recall(torch.rand_like(mass_c), mass_c, ks)

        surp_c = surp.view(B, n_full, ec)
        _, top_idx = torch.topk(surp_c, k=ks, dim=-1, sorted=False)
        top_idx, _ = torch.sort(top_idx, dim=-1)
        chunk_offs = (torch.arange(n_full, device=q_raw.device) * ec).view(1, n_full, 1)
        abs_idx = (top_idx + chunk_offs).reshape(B, n_full * ks)
        M = n_full * ks

        g_idx = abs_idx.unsqueeze(1).unsqueeze(-1).expand(B, H, M, Dh)
        K_ep = torch.gather(k_ep_all, dim=2, index=g_idx)
        V_ep = torch.gather(vh, dim=2, index=g_idx)

        log_surv_cum = self._compute_log_surv(K_ep, n_full)

        n_q_chunks = (T + ec - 1) // ec
        T_qpad = n_q_chunks * ec
        pad = T_qpad - T
        q_pad = F.pad(q_ep, (0, 0, 0, pad)) if pad > 0 else q_ep
        q_c = q_pad.view(B, H, n_q_chunks, ec, Dh)

        ep_scale = (F.softplus(self.raw_ep_scale) + 4.0).float().view(1, H, 1, 1)
        null_l = self.null_logit.float().view(1, H, 1, 1)

        o_chunks = []
        with torch.amp.autocast(device_type=q_raw.device.type, enabled=False):
            Kf = K_ep.float()
            Vf = V_ep.float()
            o_chunks.append(torch.zeros(B, H, ec, Dh, device=q_raw.device, dtype=torch.float32))
            for cq in range(1, n_q_chunks):
                c_last = min(cq - 1, n_full - 1)
                n_vis = (c_last + 1) * ks
                qc = q_c[:, :, cq].float()
                dots = ep_scale * torch.matmul(qc, Kf[:, :, :n_vis].transpose(-1, -2))
                ls = log_surv_cum[:, :, :n_vis, c_last].unsqueeze(2)
                logits = dots + ls
                nl = null_l.expand(B, H, ec, 1)
                w = torch.softmax(torch.cat([logits, nl], dim=-1), dim=-1)[..., :-1]
                o_chunks.append(torch.matmul(w, Vf[:, :, :n_vis]))
        o_ep = torch.stack(o_chunks, dim=2).reshape(B, H, T_qpad, Dh)[:, :, :T]
        return o_ep.to(vh.dtype), aux_loss

    def forward(self, x: torch.Tensor, compute_recall_stats: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        zero = x.new_tensor(0.0, dtype=torch.float32)
        if T == 0:
            return x.clone(), zero

        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)

        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.01, 2.0)
        q_raw, k_raw, v_raw = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q_raw.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        kh = F.normalize(k_raw.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v_raw.view(B, T, H, Dh).transpose(1, 2)

        P_log, chi_all, U_all = triton_wy_build_state(kh, vh, beta, eta, chunk_size=self.chunk_size)
        o_work = triton_wy_readout(qh, kh, P_log, chi_all, U_all, chunk_size=self.chunk_size)

        aux_loss = zero
        if self.use_episodic:
            u_tok = extract_u_tokens(U_all, T)
            do_aux = self.training and (self.routing_mode == "hindsight_learned")
            o_ep, aux_loss = self._episodic_read(ht, q_raw, k_raw, vh, u_tok, compute_aux=do_aux, compute_recall_stats=compute_recall_stats)
            ep_g = torch.sigmoid(self.raw_ep_gate).to(o_work.dtype)
            o = o_work + ep_g * o_ep
        else:
            o = o_work

        o_flat = o.transpose(1, 2).reshape(B, T, D)
        hop = F.linear(o_flat, self.w_o)
        if self.use_lag1 and T > 1:
            hop = hop + F.linear(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o), aux_loss


class HindsightEpisodicDeltaNet(nn.Module):
    """TrueDense-k1 stack with hindsight-distilled causal episodic utility routing."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 416,
        chunk_size: int = 64,
        conv_k: int = 4,
        ep_layers: tuple[int, ...] = (2, 5),
        ep_chunk: int = 16,
        ep_k_slots: int = 2,
        routing_mode: str = "hindsight_learned",
        distill_temp: float = 0.25,
        use_lag1: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.Dh = d_model // n_heads
        self.n_layers = n_layers
        self.conv_k = conv_k
        self.ep_layers = tuple(ep_layers)
        self.routing_mode = routing_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                HindsightEpisodicBlock(
                    d_model, n_heads, d_ff, chunk_size=chunk_size, conv_k=conv_k,
                    use_episodic=(i in self.ep_layers), ep_chunk=ep_chunk, ep_k_slots=ep_k_slots,
                    routing_mode=routing_mode, distill_temp=distill_temp, use_lag1=use_lag1,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def set_routing_mode(self, mode: str) -> None:
        assert mode in ("hindsight_learned", "wy_surprise", "random")
        self.routing_mode = mode
        for blk in self.blocks:
            blk.routing_mode = mode

    def ep_gates(self) -> list[float]:
        return [round(torch.sigmoid(blk.raw_ep_gate).item(), 3) for blk in self.blocks if blk.use_episodic]

    def alpha_innovs(self) -> list[float]:
        return [round(float(blk.alpha_innov.item()), 3) for blk in self.blocks if blk.use_episodic]

    def recall_stats(self) -> list[dict]:
        return [
            {
                "learned": blk.last_top_recall_learned,
                "raw_wy": blk.last_top_recall_raw,
                "random": blk.last_top_recall_rand,
            }
            for blk in self.blocks if blk.use_episodic
        ]

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(self, x: torch.Tensor, n_loops=None, return_extras: bool = False, compute_recall_stats: bool = False):
        h = self.tok_emb(x)
        aux_total = h.new_tensor(0.0, dtype=torch.float32)
        n_ep = 0
        for blk in self.blocks:
            h, aux = blk(h, compute_recall_stats=compute_recall_stats)
            if blk.use_episodic:
                aux_total = aux_total + aux
                n_ep += 1
        aux_mean = aux_total / max(n_ep, 1)
        out = self.norm(h)
        logits = self.readout_from_flat(out)
        return (logits, aux_mean, out, h) if return_extras else (logits, aux_mean)


def self_check() -> None:
    torch.manual_seed(0)
    m = HindsightEpisodicDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=2)
    for blk in m.blocks:
        blk.conv_taps.data.normal_(std=0.1)

    # 1. Boundaries + zero aux_loss in eval mode + strict causality in BOTH eval & train
    m.eval()
    with torch.no_grad():
        for TL in (0, 1, 2, 3, 25, 32):
            xt = torch.randint(0, 32, (2, TL))
            lt, ax = m(xt)
            assert lt.shape == (2, TL, 32) and ax.item() == 0.0
            if TL > 0:
                assert torch.isfinite(lt).all()

        x = torch.randint(0, 32, (2, 24))
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 32
        l1, _ = m(x)
        l2, _ = m(x2)
        cdiff_eval = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff_eval < 1e-5, f"Hindsight eval causality leak: {cdiff_eval}"

    # Train-mode forward causality of logits + finite non-null grads on ALL params (incl. util_w1/w2!)
    m.train()
    lt1, ax1 = m(x)
    lt2, _ = m(x2)
    cdiff_train = (lt1[:, :12] - lt2[:, :12]).abs().max().item()
    assert cdiff_train < 1e-5, f"Hindsight train causality leak: {cdiff_train}"
    assert ax1.item() > 0.0 and torch.isfinite(ax1)
    (lt1.pow(2).mean() + 0.1 * ax1).backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad Hindsight.{nm}"

    print(f"hindsight_episodic.self_check PASSED | causal_eval={cdiff_eval:.2e} | causal_train={cdiff_train:.2e} | aux={ax1.item():.4f}")


if __name__ == "__main__":
    self_check()
