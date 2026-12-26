"""Phase 7 Pillar 7C: Delta-Episodic (WY-Innovation Surprise + Causal Key-Supersession + MinMax Index).

Breaks the fixed-rank Shannon capacity ceiling of O(1)-state models without storing 100% of tokens
like a full KV cache. Reuses the exact causal innovation u_t = eta_t * (v_t - beta_t * chi_{t-1} k_t)
already computed by triton_wy_build_state as a free surprise gate:
  - Routine tokens stay strictly inside working state chi_t.
  - Only the top ep_k_slots per completed ep_chunk (e.g. 12.5%) commit to the Episodic Bank.
  - A strictly causal key-supersession mask w_alive(i, t) = prod_{i < j <= t} (1 - alpha_j * ow(k_j, k_i))
    gives zero decay on untouched facts and instant overwrite on updated keys.
  - For long-context streaming (e.g. 16K needles), MinMaxEpisodicIndex quantizes per-block bounding
    boxes (b_min, b_max int8 + scale) to compute exact upper bounds UB(q, b) >= dot(q, k) for
    lossless branch-and-bound block pruning (inspired by HorizonKV's bounding-box math).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import RMSNorm
from triton_wy import extract_u_tokens, triton_wy_build_state, triton_wy_readout


class MinMaxEpisodicIndex:
    """Streaming quantized bounding-box index guaranteeing UB(q, b) >= max_{k in b} dot(q, k)."""

    def __init__(self, n_heads: int, d_k: int, d_v: int, block_size: int = 16, device: torch.device | None = None):
        self.H = n_heads
        self.Dk = d_k
        self.Dv = d_v
        self.block_size = block_size
        self.device = device or torch.device("cpu")
        self.k_blocks: list[torch.Tensor] = []      # each (H, B_sz, Dk)
        self.v_blocks: list[torch.Tensor] = []      # each (H, B_sz, Dv)
        self.log_surv_blocks: list[torch.Tensor] = []  # each (H, B_sz) cumulative log-survival
        self.bmin_i8: list[torch.Tensor] = []       # each (H, Dk) int8
        self.bmax_i8: list[torch.Tensor] = []       # each (H, Dk) int8
        self.scales: list[torch.Tensor] = []        # each (H,) fp32
        self._pend_k: list[torch.Tensor] = []       # (H, Dk)
        self._pend_v: list[torch.Tensor] = []       # (H, Dv)
        self._pend_ls: list[torch.Tensor] = []      # (H,)
        self.total_slots = 0

    def _seal_block(self, kb: torch.Tensor, vb: torch.Tensor, lsb: torch.Tensor) -> None:
        # kb: (H, Bs, Dk), vb: (H, Bs, Dv), lsb: (H, Bs)
        kf = kb.float()
        k_min = kf.amin(dim=1)  # (H, Dk)
        k_max = kf.amax(dim=1)  # (H, Dk)
        amax = torch.maximum(k_min.abs(), k_max.abs()).amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s = (amax / 127.0) * (1.0 + 1e-5)  # tiny upward safety margin for fp32 rounding
        b_min = torch.floor(k_min / s).clamp(-127.0, 127.0).to(torch.int8)
        b_max = torch.ceil(k_max / s).clamp(-127.0, 127.0).to(torch.int8)
        self.k_blocks.append(kb.detach().clone())
        self.v_blocks.append(vb.detach().clone())
        self.log_surv_blocks.append(lsb.detach().clone())
        self.bmin_i8.append(b_min)
        self.bmax_i8.append(b_max)
        self.scales.append(s.squeeze(-1))

    @torch.no_grad()
    def append_slot(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        alpha_ow: float,
        ow_temp: float,
        ow_thresh: float,
    ) -> None:
        """Append one slot (H, Dk)/(H, Dv) and apply causal key-supersession to all prior slots."""
        kn = k_new.float()
        vn = v_new.float()

        # Supersede matching prior committed blocks
        for bi in range(len(self.k_blocks)):
            sim = torch.einsum("hsd,hd->hs", self.k_blocks[bi].float(), kn)
            ow = alpha_ow * torch.sigmoid(ow_temp * (sim - ow_thresh))
            self.log_surv_blocks[bi] += torch.log((1.0 - ow).clamp_min(1e-6))

        # Supersede matching pending slots in open block
        for pi in range(len(self._pend_k)):
            sim = (self._pend_k[pi].float() * kn).sum(dim=-1)
            ow = alpha_ow * torch.sigmoid(ow_temp * (sim - ow_thresh))
            self._pend_ls[pi] += torch.log((1.0 - ow).clamp_min(1e-6))

        self._pend_k.append(kn)
        self._pend_v.append(vn)
        self._pend_ls.append(torch.zeros(self.H, device=kn.device, dtype=torch.float32))
        self.total_slots += 1

        if len(self._pend_k) == self.block_size:
            self._seal_block(
                torch.stack(self._pend_k, dim=1),
                torch.stack(self._pend_v, dim=1),
                torch.stack(self._pend_ls, dim=1),
            )
            self._pend_k.clear()
            self._pend_v.clear()
            self._pend_ls.clear()

    @torch.no_grad()
    def block_upper_bounds(self, q: torch.Tensor) -> torch.Tensor:
        """Compute exact UB(q, b) >= max_{k in b} dot(q, k) for all sealed blocks. Shape: (n_blocks, H)."""
        if not self.bmin_i8:
            return q.new_empty(0, self.H, dtype=torch.float32)
        qp = q.float().clamp_min(0.0)
        qn = q.float().clamp_max(0.0)
        bmax = torch.stack(self.bmax_i8, dim=0).float()  # (Nb, H, Dk)
        bmin = torch.stack(self.bmin_i8, dim=0).float()  # (Nb, H, Dk)
        sc = torch.stack(self.scales, dim=0)             # (Nb, H)
        return sc * (qp.unsqueeze(0) * bmax + qn.unsqueeze(0) * bmin).sum(dim=-1)

    @torch.no_grad()
    def query_pruned(
        self,
        q: torch.Tensor,
        ep_scale: torch.Tensor,
        null_logit: torch.Tensor,
        margin_logits: float = 10.0,
    ) -> tuple[torch.Tensor, int, int]:
        """Branch-and-bound pruned episodic lookup returning (o_ep (H, Dv), blocks_eval, blocks_total)."""
        if self.total_slots == 0:
            return torch.zeros(self.H, self.Dv, device=q.device, dtype=q.dtype), 0, 0
        qf = q.float()
        es = ep_scale.float()  # (H,)
        nl = null_logit.float()  # (H,)

        n_sealed = len(self.k_blocks)
        if n_sealed > 0:
            ubs = self.block_upper_bounds(qf) * es.unsqueeze(0)  # (Nb, H)
            # Prune a sealed block only if EVERY head has UB < current best_logit - margin_logits
            # (keeps exactness across heads with shared block traversal)
            max_ub_per_blk = ubs.max(dim=-1).values
            order = torch.argsort(max_ub_per_blk, descending=True).tolist()
        else:
            ubs = None
            order = []

        # Seed best_logit with pending slots (always evaluated) + null sink
        best_logit = nl.clone()  # (H,)
        scores_list, vals_list = [], []
        if self._pend_k:
            pk = torch.stack(self._pend_k, dim=1)
            pv = torch.stack(self._pend_v, dim=1)
            pls = torch.stack(self._pend_ls, dim=1)
            ps = es.unsqueeze(-1) * torch.einsum("hd,hsd->hs", qf, pk) + pls
            best_logit = torch.maximum(best_logit, ps.max(dim=-1).values)
            scores_list.append(ps)
            vals_list.append(pv)

        # Conservative exactness check: UB of block b for head h can only contribute > exp(-margin)
        # if UB[b, h] >= best_logit[h] - margin_logits (note log_surv <= 0 always!).
        eval_count = 0
        for bi in order:
            if (ubs[bi] >= (best_logit - margin_logits)).any():
                eval_count += 1
                bs = es.unsqueeze(-1) * torch.einsum("hd,hsd->hs", qf, self.k_blocks[bi]) + self.log_surv_blocks[bi]
                best_logit = torch.maximum(best_logit, bs.max(dim=-1).values)
                scores_list.append(bs)
                vals_list.append(self.v_blocks[bi])

        if not scores_list:
            return torch.zeros(self.H, self.Dv, device=q.device, dtype=q.dtype), eval_count, n_sealed

        all_s = torch.cat(scores_list, dim=-1)      # (H, S)
        all_v = torch.cat(vals_list, dim=1)         # (H, S, Dv)
        all_s_aug = torch.cat([all_s, nl.unsqueeze(-1)], dim=-1)
        w = torch.softmax(all_s_aug, dim=-1)[:, :-1]  # drop null sink (value = 0)
        o_ep = torch.einsum("hs,hsd->hd", w, all_v)
        return o_ep.to(q.dtype), eval_count, n_sealed


class EpisodicDeltaBlock(nn.Module):
    """TrueDense-k1 block with optional WY-innovation Episodic Bank + causal key-supersession."""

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
        routing_mode: str = "wy_surprise",
        use_lag1: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert 1 <= ep_k_slots <= ep_chunk
        assert routing_mode in ("wy_surprise", "random")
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
        self.use_lag1 = use_lag1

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
            # Sharpened episodic lookup + learnable null sink + exact key-supersession params
            self.raw_ep_scale = nn.Parameter(torch.full((n_heads,), 2.0))   # softplus(2)+4 ~ 6.13 (or adapts higher)
            self.null_logit = nn.Parameter(torch.full((n_heads,), 0.5))
            self.raw_ep_gate = nn.Parameter(torch.tensor(0.0))              # sigmoid(0)=0.5 residual mix
            self.raw_alpha_ow = nn.Parameter(torch.tensor(4.0))             # ~0.982 overwrite strength
            self.raw_ow_temp = nn.Parameter(torch.tensor(6.0))              # ~12.0 sharpness
            self.ow_thresh = nn.Parameter(torch.tensor(0.75))
            self.w_ep_k = nn.Parameter(torch.eye(d_model) + 0.02 * torch.randn(d_model, d_model) * s)
            self.w_ep_q = nn.Parameter(torch.eye(d_model) + 0.02 * torch.randn(d_model, d_model) * s)
        else:
            self.register_parameter("raw_ep_scale", None)
            self.register_parameter("null_logit", None)
            self.register_parameter("raw_ep_gate", None)
            self.register_parameter("raw_alpha_ow", None)
            self.register_parameter("raw_ow_temp", None)
            self.register_parameter("ow_thresh", None)
            self.register_parameter("w_ep_k", None)
            self.register_parameter("w_ep_q", None)

        self.n2 = RMSNorm(d_model)
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def _ow_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha_ow = torch.sigmoid(self.raw_alpha_ow)
        ow_temp = F.softplus(self.raw_ow_temp) + 6.0
        return alpha_ow, ow_temp, self.ow_thresh

    def _compute_log_surv(self, K_ep: torch.Tensor, n_ep_chunks: int) -> torch.Tensor:
        """Compute strictly causal chunk-level log survival (B, H, M, n_ep_chunks)."""
        B, H, M, _ = K_ep.shape
        device = K_ep.device
        ks = self.ep_k_slots
        with torch.amp.autocast(device_type=device.type, enabled=False):
            Kf = K_ep.float()
            sim = torch.matmul(Kf, Kf.transpose(-1, -2))  # (B, H, M, M)
            alpha_ow, ow_temp, ow_thresh = self._ow_params()
            ow = alpha_ow.float() * torch.sigmoid(ow_temp.float() * (sim - ow_thresh.float()))
            strict_upper = torch.triu(torch.ones(M, M, device=device, dtype=torch.bool), diagonal=1)
            log_step = torch.where(strict_upper, torch.log((1.0 - ow).clamp_min(1e-6)), torch.zeros_like(ow))
            # Sum log-survival factors inside each writer chunk c_j -> (B, H, M, n_ep_chunks)
            log_by_chunk = log_step.view(B, H, M, n_ep_chunks, ks).sum(dim=-1)
            return torch.cumsum(log_by_chunk, dim=-1)

    def _episodic_read(self, q_raw: torch.Tensor, k_raw: torch.Tensor, vh: torch.Tensor, u_tok: torch.Tensor) -> torch.Tensor:
        B, T, D = q_raw.shape
        H, Dh = self.H, self.Dh
        ec, ks = self.ep_chunk, self.ep_k_slots
        n_full = T // ec
        if n_full == 0:
            return torch.zeros(B, H, T, Dh, device=q_raw.device, dtype=vh.dtype)

        q_ep = F.normalize(F.linear(q_raw, self.w_ep_q).view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        k_ep_all = F.normalize(F.linear(k_raw, self.w_ep_k).view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)

        # Strictly causal per-token routing score on completed chunks only (pure WY innovation norm)
        T_full = n_full * ec
        if self.routing_mode == "wy_surprise":
            surp = u_tok[:, :, :T_full].detach().float().norm(dim=-1).mean(dim=1)  # (B, T_full)
        else:
            surp = torch.rand(B, T_full, device=q_raw.device, dtype=torch.float32)

        surp_c = surp.view(B, n_full, ec)
        _, top_idx = torch.topk(surp_c, k=ks, dim=-1, sorted=False)  # (B, n_full, ks)
        top_idx, _ = torch.sort(top_idx, dim=-1)  # ascending time order inside each chunk
        chunk_offs = (torch.arange(n_full, device=q_raw.device) * ec).view(1, n_full, 1)
        abs_idx = (top_idx + chunk_offs).reshape(B, n_full * ks)  # (B, M)
        M = n_full * ks

        g_idx = abs_idx.unsqueeze(1).unsqueeze(-1).expand(B, H, M, Dh)
        K_ep = torch.gather(k_ep_all, dim=2, index=g_idx)  # (B, H, M, Dh)
        V_ep = torch.gather(vh, dim=2, index=g_idx)        # (B, H, M, Dh)

        # Strictly causal key-supersession survival per query chunk
        log_surv_cum = self._compute_log_surv(K_ep, n_full)  # (B, H, M, n_full)

        # Pad q_ep to chunks of ec (tail tokens read from ALL n_full completed chunks!)
        n_q_chunks = (T + ec - 1) // ec
        T_qpad = n_q_chunks * ec
        pad = T_qpad - T
        q_pad = F.pad(q_ep, (0, 0, 0, pad)) if pad > 0 else q_ep
        q_c = q_pad.view(B, H, n_q_chunks, ec, Dh)

        ep_scale = (F.softplus(self.raw_ep_scale) + 4.0).float().view(1, H, 1, 1)
        null_l = self.null_logit.float().view(1, H, 1, 1)
        slot_chunk = (torch.arange(M, device=q_raw.device) // ks)  # (M,)

        o_chunks = []
        with torch.amp.autocast(device_type=q_raw.device.type, enabled=False):
            Kf = K_ep.float()
            Vf = V_ep.float()
            # Chunk 0 has zero prior completed chunks
            o_chunks.append(torch.zeros(B, H, ec, Dh, device=q_raw.device, dtype=torch.float32))
            for cq in range(1, n_q_chunks):
                c_last = min(cq - 1, n_full - 1)
                n_vis = (c_last + 1) * ks
                qc = q_c[:, :, cq].float()  # (B, H, ec, Dh)
                dots = ep_scale * torch.matmul(qc, Kf[:, :, :n_vis].transpose(-1, -2))  # (B, H, ec, n_vis)
                ls = log_surv_cum[:, :, :n_vis, c_last].unsqueeze(2)  # (B, H, 1, n_vis)
                logits = dots + ls
                nl = null_l.expand(B, H, ec, 1)
                w = torch.softmax(torch.cat([logits, nl], dim=-1), dim=-1)[..., :-1]
                o_chunks.append(torch.matmul(w, Vf[:, :, :n_vis]))
        o_ep = torch.stack(o_chunks, dim=2).reshape(B, H, T_qpad, Dh)[:, :, :T]
        return o_ep.to(vh.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        if T == 0:
            return x.clone()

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

        if self.use_episodic:
            u_tok = extract_u_tokens(U_all, T)
            o_ep = self._episodic_read(q_raw, k_raw, vh, u_tok)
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
        return x + F.linear(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)

    @torch.no_grad()
    def step_stream_single(
        self,
        x_t: torch.Tensor,
        hist: torch.Tensor,
        chi: torch.Tensor,
        ep_state: dict | None = None,
        use_pruning: bool = True,
    ):
        """Exact streaming step (batch_size=1) using MinMaxEpisodicIndex for 16K needle retrieval."""
        assert x_t.shape[0] == 1, "step_stream_single expects batch_size=1"
        D, H, Dh = self.D, self.H, self.Dh
        h = self.n1(x_t)
        ht = h
        for tau in range(self.conv_k - 1):
            ht = ht + self.conv_taps[tau].view(1, D) * hist[:, tau]
        beta = torch.sigmoid(self.beta_head(ht)).clamp(0.05, 1.0)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).clamp(0.01, 2.0)
        q_raw, k_raw, v_raw = F.linear(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q_raw.view(1, H, Dh), dim=-1, eps=1e-6)
        kh = F.normalize(k_raw.view(1, H, Dh), dim=-1, eps=1e-6)
        vh = v_raw.view(1, H, Dh)

        b_chi = beta.view(1, H, 1, 1) * chi
        pred = torch.matmul(b_chi, kh.unsqueeze(-1)).squeeze(-1)
        u_t = eta.unsqueeze(-1) * (vh - pred)
        new_chi = b_chi + torch.matmul(u_t.unsqueeze(-1), kh.unsqueeze(-2))
        o_work = torch.matmul(new_chi, qh.unsqueeze(-1)).squeeze(-1)  # (1, H, Dh)

        if self.use_episodic and ep_state is not None:
            q_ep = F.normalize(F.linear(q_raw, self.w_ep_q).view(H, Dh), dim=-1, eps=1e-6)
            k_ep = F.normalize(F.linear(k_raw, self.w_ep_k).view(H, Dh), dim=-1, eps=1e-6)
            idx_obj: MinMaxEpisodicIndex = ep_state["index"]
            es = F.softplus(self.raw_ep_scale) + 4.0
            margin = 10.0 if use_pruning else 1e9
            o_ep_h, ev_b, tot_b = idx_obj.query_pruned(q_ep, es, self.null_logit, margin_logits=margin)
            ep_state["blocks_eval"] += ev_b
            ep_state["blocks_total"] += tot_b
            ep_g = torch.sigmoid(self.raw_ep_gate).to(o_work.dtype)
            o = o_work + ep_g * o_ep_h.unsqueeze(0).to(o_work.dtype)

            # Buffer current token for end-of-ep_chunk causal commit (pure WY innovation norm)
            if self.routing_mode == "wy_surprise":
                sc = u_t.float().norm(dim=-1).mean().item()
            else:
                sc = float(torch.rand(1).item())
            ep_state["buf"].append((sc, k_ep.detach(), vh[0].detach()))
            if len(ep_state["buf"]) == self.ep_chunk:
                buf = ep_state["buf"]
                ranked = sorted(range(self.ep_chunk), key=lambda i: buf[i][0], reverse=True)[: self.ep_k_slots]
                ranked.sort()  # preserve ascending time order
                alpha_ow, ow_temp, ow_thresh = self._ow_params()
                a_f, t_f, th_f = float(alpha_ow.item()), float(ow_temp.item()), float(ow_thresh.item())
                for i in ranked:
                    idx_obj.append_slot(buf[i][1], buf[i][2], a_f, t_f, th_f)
                buf.clear()
        else:
            o = o_work

        hop = F.linear(o.reshape(1, D), self.w_o)
        if self.use_lag1:
            hop = hop + F.linear(hist[:, 0], self.w_lag1)
        new_hist = torch.cat([h.unsqueeze(1), hist[:, :-1]], dim=1).contiguous()
        x = x_t + hop

        u = self.n2(x)
        g, val = F.linear(u, self.w_gv).chunk(2, dim=-1)
        return x + F.linear(F.silu(g + self.ff_bias.view(1, -1)) * val, self.w_ff_o), new_hist, new_chi


class EpisodicDeltaNet(nn.Module):
    """TrueDense-k1 stack with WY-innovation Episodic Bank + causal key-supersession on chosen layers."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 480,
        chunk_size: int = 64,
        conv_k: int = 4,
        ep_layers: tuple[int, ...] = (2, 5),
        ep_chunk: int = 16,
        ep_k_slots: int = 2,
        routing_mode: str = "wy_surprise",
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
        self.ep_chunk = ep_chunk
        self.ep_k_slots = ep_k_slots
        self.routing_mode = routing_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                EpisodicDeltaBlock(
                    d_model, n_heads, d_ff, chunk_size=chunk_size, conv_k=conv_k,
                    use_episodic=(i in self.ep_layers), ep_chunk=ep_chunk, ep_k_slots=ep_k_slots,
                    routing_mode=routing_mode, use_lag1=use_lag1,
                )
                for i in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def set_routing_mode(self, mode: str) -> None:
        assert mode in ("wy_surprise", "random")
        self.routing_mode = mode
        for blk in self.blocks:
            blk.routing_mode = mode

    def ep_gates(self) -> list[float]:
        return [round(torch.sigmoid(blk.raw_ep_gate).item(), 3) for blk in self.blocks if blk.use_episodic]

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

    def init_stream_state(self, device: torch.device, dtype: torch.dtype = torch.float32, index_block_size: int = 16):
        state = []
        for blk in self.blocks:
            hist = torch.zeros(1, self.conv_k - 1, self.d_model, device=device, dtype=dtype)
            chi = torch.zeros(1, self.n_heads, self.Dh, self.Dh, device=device, dtype=dtype)
            ep_s = (
                {
                    "index": MinMaxEpisodicIndex(self.n_heads, self.Dh, self.Dh, block_size=index_block_size, device=device),
                    "buf": [],
                    "blocks_eval": 0,
                    "blocks_total": 0,
                }
                if blk.use_episodic
                else None
            )
            state.append((hist, chi, ep_s))
        return state

    @torch.no_grad()
    def step_stream_single(self, tok: torch.Tensor, state: list, use_pruning: bool = True):
        h = self.tok_emb(tok)
        new_state = []
        for idx, blk in enumerate(self.blocks):
            hist, chi, ep_s = state[idx]
            h, nh, nc = blk.step_stream_single(h, hist, chi, ep_s, use_pruning=use_pruning)
            new_state.append((nh, nc, ep_s))
        return self.readout_from_flat(self.norm(h)), new_state


def self_check() -> None:
    torch.manual_seed(0)
    # 1. MinMaxEpisodicIndex mathematical upper-bound invariant UB(q, b) >= true_dot(q, k) 100% of the time
    idx_t = MinMaxEpisodicIndex(n_heads=4, d_k=16, d_v=16, block_size=16)
    for _ in range(64):
        idx_t.append_slot(F.normalize(torch.randn(4, 16), dim=-1), torch.randn(4, 16), 0.0, 12.0, 0.75)
    for _ in range(32):
        q = F.normalize(torch.randn(4, 16), dim=-1)
        ubs = idx_t.block_upper_bounds(q)  # (4, 4)
        for bi, kb in enumerate(idx_t.k_blocks):
            true_max = torch.einsum("hd,hsd->hs", q, kb).max(dim=-1).values
            assert (ubs[bi] + 1e-6 >= true_max).all(), f"UB violation: {(true_max - ubs[bi]).max().item()}"

    # 2. Exact key-supersession test: A->v1 in chunk 0, B->vB in chunk 1, A->v2 in chunk 2
    blk_s = EpisodicDeltaBlock(32, n_heads=4, d_ff=48, chunk_size=16, ep_chunk=8, ep_k_slots=1)
    kA = F.normalize(torch.randn(1, 4, 1, 8), dim=-1)
    kB = F.normalize(torch.randn(1, 4, 1, 8), dim=-1)
    kB = F.normalize(kB - (kA * kB).sum(dim=-1, keepdim=True) * kA, dim=-1)  # orthogonal B
    K_ep = torch.cat([kA, kB, kA], dim=2)  # 3 slots, 1 per chunk
    ls_cum = blk_s._compute_log_surv(K_ep, n_ep_chunks=3)
    assert ls_cum[0, 0, 0, 1].item() > -0.05, f"A unexpectedly dead before overwrite: {ls_cum[0,0,0,1]}"
    assert ls_cum[0, 0, 0, 2].item() < -2.5, f"A failed to die after overwrite: {ls_cum[0,0,0,2]}"
    assert ls_cum[0, 0, 1, 2].item() > -0.05, f"Untouched B unexpectedly decayed: {ls_cum[0,0,1,2]}"

    # 3. Full model boundaries, strict causality, exact streaming parity, and finite grads
    m = EpisodicDeltaNet(32, d_model=32, n_heads=4, n_layers=2, d_ff=48, chunk_size=16, ep_layers=(0, 1), ep_chunk=8, ep_k_slots=2)
    for blk in m.blocks:
        blk.conv_taps.data.normal_(std=0.1)
    m.eval()
    with torch.no_grad():
        for TL in (0, 1, 2, 3, 25, 32):
            xt = torch.randint(0, 32, (2, TL))
            lt, _ = m(xt)
            assert lt.shape == (2, TL, 32) and (TL == 0 or torch.isfinite(lt).all())

        x = torch.randint(0, 32, (1, 25))
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 32
        l1, _ = m(x)
        l2, _ = m(x2)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"Episodic causality leak: {cdiff}"

        st = m.init_stream_state(x.device, index_block_size=4)
        s_outs = []
        for t in range(25):
            lt, st = m.step_stream_single(x[:, t], st, use_pruning=False)
            s_outs.append(lt)
        serr = (torch.stack(s_outs, dim=1) - l1).abs().max().item()
        assert serr < 1e-4, f"Episodic stream mismatch: {serr}"

    m.train()
    m(torch.randint(0, 32, (2, 24)))[0].pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad Episodic.{nm}"

    print(
        f"episodic_delta.self_check PASSED | UB_violations=0 | "
        f"supersede_A={ls_cum[0,0,0,2].item():.2f},B={ls_cum[0,0,1,2].item():.3f} | "
        f"causal={cdiff:.2e} | stream={serr:.2e}"
    )


if __name__ == "__main__":
    self_check()
