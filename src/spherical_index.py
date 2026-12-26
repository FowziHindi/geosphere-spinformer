"""Phase 8 Pillar 8B: Spherical-Cap Geodesic Branch-and-Bound Index on S^{d-1}.

Replaces 7C's axis-aligned int8 bounding box (0.0% pruning at Dk=8 due to isotropy on [-1,1]^d)
with online centroid-clustered minimum enclosing spherical caps (mu_b, theta_b) on unit sphere
S^{d-1}. For any unit query q and any key k inside cap (mu, r):
    angle(q, k) >= max(0, angle(q, mu) - r)
    => dot(q, k) <= cos(max(0, phi - r)) = a * cos_r + sqrt(1 - a^2) * sin_r   (if a < cos_r, else 1)
where a = dot(q, mu). This bound is exact, vectorized, and tight on clustered neural keys.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


class SphericalCapIndex:
    """Per-head online spherical-cap index guaranteeing exact geodesic UB >= max_{k in cap} dot(q, k)."""

    def __init__(
        self,
        n_heads: int,
        d_k: int,
        d_v: int,
        max_cap_size: int = 16,
        split_cos_thresh: float = 0.55,
        device: torch.device | None = None,
    ):
        self.H = n_heads
        self.Dk = d_k
        self.Dv = d_v
        self.max_cap_size = max_cap_size
        self.split_cos_thresh = split_cos_thresh
        self.device = device or torch.device("cpu")

        init_cap = 16
        self.n_caps = [0] * n_heads
        # Allocate with zeros so masked padded slots never leak NaN into batched matmuls.
        self.mu = [torch.zeros(init_cap, d_k, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.cos_r = [torch.zeros(init_cap, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.sin_r = [torch.zeros(init_cap, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.max_ls = [torch.zeros(init_cap, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.counts = [torch.zeros(init_cap, device=self.device, dtype=torch.long) for _ in range(n_heads)]
        self.keys = [torch.zeros(init_cap, max_cap_size, d_k, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.vals = [torch.zeros(init_cap, max_cap_size, d_v, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self.log_surv = [torch.zeros(init_cap, max_cap_size, device=self.device, dtype=torch.float32) for _ in range(n_heads)]
        self._slot_arange = torch.arange(max_cap_size, device=self.device, dtype=torch.long).unsqueeze(0)
        self.total_slots = 0
        self.last_slots_eval = 0

    def _grow(self, h: int) -> None:
        old = self.mu[h].shape[0]
        self.mu[h] = torch.cat([self.mu[h], torch.zeros(old, self.Dk, device=self.device, dtype=torch.float32)], dim=0)
        self.cos_r[h] = torch.cat([self.cos_r[h], torch.zeros(old, device=self.device, dtype=torch.float32)], dim=0)
        self.sin_r[h] = torch.cat([self.sin_r[h], torch.zeros(old, device=self.device, dtype=torch.float32)], dim=0)
        self.max_ls[h] = torch.cat([self.max_ls[h], torch.zeros(old, device=self.device, dtype=torch.float32)], dim=0)
        self.counts[h] = torch.cat([self.counts[h], torch.zeros(old, device=self.device, dtype=torch.long)], dim=0)
        self.keys[h] = torch.cat([self.keys[h], torch.zeros(old, self.max_cap_size, self.Dk, device=self.device, dtype=torch.float32)], dim=0)
        self.vals[h] = torch.cat([self.vals[h], torch.zeros(old, self.max_cap_size, self.Dv, device=self.device, dtype=torch.float32)], dim=0)
        self.log_surv[h] = torch.cat([self.log_surv[h], torch.zeros(old, self.max_cap_size, device=self.device, dtype=torch.float32)], dim=0)

    def _cap_ub_head(self, h: int, q_h: torch.Tensor) -> torch.Tensor:
        """Exact geodesic UB(q_h, cap) for all active caps in head h. Shape: (C,)."""
        C = self.n_caps[h]
        if C == 0:
            return q_h.new_empty(0, dtype=torch.float32)
        a = torch.matmul(self.mu[h][:C], q_h).clamp(-1.0, 1.0)
        b_perp = (1.0 - a * a).clamp_min(0.0).sqrt()
        cr = self.cos_r[h][:C]
        sr = self.sin_r[h][:C]
        # Exact triangle inequality with tiny fp32 safety margin
        ub = torch.where(a >= cr, torch.ones_like(a), (a * cr + b_perp * sr + 2e-5).clamp_max(1.0))
        return ub

    @torch.no_grad()
    def block_upper_bounds(self, q: torch.Tensor) -> list[torch.Tensor]:
        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        return [self._cap_ub_head(h, qf[h]) for h in range(self.H)]

    @torch.no_grad()
    def append_slot(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        alpha_ow: float,
        ow_temp: float,
        ow_thresh: float,
        prune_writes: bool = True,
        slot_ls: torch.Tensor | None = None,
    ) -> None:
        """Append one slot (H, Dk)/(H, Dv) with vectorized exact geodesic-pruned causal key-supersession."""
        kn = F.normalize(k_new.float(), dim=-1, eps=1e-6)
        vn = v_new.float()
        ow_cut = ow_thresh - (16.0 / max(ow_temp, 1e-6))

        for h in range(self.H):
            kh = kn[h]
            vh = vn[h]
            C = self.n_caps[h]
            ls_val = float(slot_ls[h].item()) if slot_ls is not None else 0.0

            # 1. Vectorized causal key-supersession on prior caps
            if C > 0 and alpha_ow > 0.0:
                if prune_writes:
                    ubs = self._cap_ub_head(h, kh)
                    cand_ids = torch.nonzero(ubs >= ow_cut, as_tuple=False).squeeze(-1)
                else:
                    cand_ids = torch.arange(C, device=self.device, dtype=torch.long)

                if cand_ids.numel() > 0:
                    sims = torch.matmul(self.keys[h][cand_ids], kh)  # (Kc, S)
                    ow = alpha_ow * torch.sigmoid(ow_temp * (sims - ow_thresh))
                    mask_c = self._slot_arange < self.counts[h][cand_ids].unsqueeze(1)
                    dls = torch.log((1.0 - ow).clamp_min(1e-6)).masked_fill(~mask_c, 0.0)
                    new_ls = self.log_surv[h][cand_ids] + dls
                    self.log_surv[h][cand_ids] = new_ls
                    self.max_ls[h][cand_ids] = new_ls.masked_fill(~mask_c, float("-inf")).max(dim=1).values

            # 2. Assign to closest non-full cap if dot(mu, k) >= split_cos_thresh, else open new cap
            best_ci = -1
            if C > 0:
                dots = torch.matmul(self.mu[h][:C], kh)
                open_mask = self.counts[h][:C] < self.max_cap_size
                if open_mask.any():
                    dots_open = dots.masked_fill(~open_mask, -2.0)
                    ci_max = int(dots_open.argmax().item())
                    if float(dots_open[ci_max].item()) >= self.split_cos_thresh:
                        best_ci = ci_max

            if best_ci >= 0:
                pos = int(self.counts[h][best_ci].item())
                self.keys[h][best_ci, pos] = kh
                self.vals[h][best_ci, pos] = vh
                self.log_surv[h][best_ci, pos] = ls_val
                cnt = pos + 1
                self.counts[h][best_ci] = cnt
                # Recompute exact centroid & enclosing cap radius over <= max_cap_size keys (0 UB drift)
                k_cap = self.keys[h][best_ci, :cnt]
                mu_new = F.normalize(k_cap.mean(dim=0), dim=-1, eps=1e-6)
                min_dot = float(torch.matmul(k_cap, mu_new).min().clamp(-1.0, 1.0).item())
                r = math.acos(min_dot)
                self.mu[h][best_ci] = mu_new
                self.cos_r[h][best_ci] = math.cos(r)
                self.sin_r[h][best_ci] = math.sin(r)
                self.max_ls[h][best_ci] = self.log_surv[h][best_ci, :cnt].max()
            else:
                if C == self.mu[h].shape[0]:
                    self._grow(h)
                self.mu[h][C] = kh
                self.cos_r[h][C] = 1.0
                self.sin_r[h][C] = 0.0
                self.max_ls[h][C] = ls_val
                self.keys[h][C, 0] = kh
                self.vals[h][C, 0] = vh
                self.log_surv[h][C, 0] = ls_val
                self.counts[h][C] = 1
                self.n_caps[h] = C + 1

        self.total_slots += 1

    @torch.no_grad()
    def query_pruned(
        self,
        q: torch.Tensor,
        ep_scale: torch.Tensor,
        null_logit: torch.Tensor,
        margin_logits: float = 14.0,
    ) -> tuple[torch.Tensor, int, int]:
        """2-pass adaptive exact vectorized branch-and-bound lookup.

        Returns (o_ep (H, Dv), caps_eval, caps_total) and updates self.last_slots_eval.
        """
        if self.total_slots == 0:
            self.last_slots_eval = 0
            return torch.zeros(self.H, self.Dv, device=q.device, dtype=q.dtype), 0, 0

        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        es = ep_scale.float()
        nl = null_logit.float()
        out = torch.zeros(self.H, self.Dv, device=q.device, dtype=torch.float32)
        tot_eval, tot_caps, tot_slots_eval = 0, 0, 0
        slot_ar = self._slot_arange

        for h in range(self.H):
            C = self.n_caps[h]
            tot_caps += C
            if C == 0:
                continue
            qh = qf[h]
            eh = es[h]
            nl_h = float(nl[h].item())
            ub_l = eh * self._cap_ub_head(h, qh) + self.max_ls[h][:C]

            ub_max_val, ci0_t = ub_l.max(dim=0)
            if float(ub_max_val.item()) < nl_h - margin_logits:
                continue  # null sink dominates every cap

            ci0 = int(ci0_t.item())
            cnt0 = int(self.counts[h][ci0].item())
            sc0 = eh * torch.matmul(self.keys[h][ci0, :cnt0], qh) + self.log_surv[h][ci0, :cnt0]
            lb = max(nl_h, float(sc0.max().item()))
            eval_h = 1
            slots_h = cnt0

            s_parts = [sc0]
            v_parts = [self.vals[h][ci0, :cnt0]]

            rem_mask = ub_l >= (lb - margin_logits)
            rem_mask[ci0] = False
            rem_ids = torch.nonzero(rem_mask, as_tuple=False).squeeze(-1)

            # Pass 1b safeguard: if many caps survive, probe top 4 by UB to tighten lb in one tiny batch
            if rem_ids.numel() > 16:
                k_probe = min(4, int(rem_ids.numel()))
                top_local = torch.topk(ub_l[rem_ids], k=k_probe, sorted=False).indices
                probe_ids = rem_ids[top_local]
                m_p = slot_ar < self.counts[h][probe_ids].unsqueeze(1)
                sc_p = eh * torch.matmul(self.keys[h][probe_ids], qh) + self.log_surv[h][probe_ids]
                sc_p = sc_p.masked_fill(~m_p, float("-inf"))
                lb_p = float(sc_p.max().item())
                if lb_p > lb:
                    lb = lb_p
                eval_h += k_probe
                slots_h += int(m_p.sum().item())
                s_parts.append(sc_p.reshape(-1))
                v_parts.append(self.vals[h][probe_ids].reshape(-1, self.Dv))
                rem_mask[probe_ids] = False
                rem_mask &= (ub_l >= (lb - margin_logits))
                rem_ids = torch.nonzero(rem_mask, as_tuple=False).squeeze(-1)

            # Pass 2: batched matmul over all remaining surviving caps
            if rem_ids.numel() > 0:
                m_r = slot_ar < self.counts[h][rem_ids].unsqueeze(1)
                sc_r = eh * torch.matmul(self.keys[h][rem_ids], qh) + self.log_surv[h][rem_ids]
                sc_r = sc_r.masked_fill(~m_r, float("-inf"))
                eval_h += int(rem_ids.numel())
                slots_h += int(m_r.sum().item())
                s_parts.append(sc_r.reshape(-1))
                v_parts.append(self.vals[h][rem_ids].reshape(-1, self.Dv))

            tot_eval += eval_h
            tot_slots_eval += slots_h

            all_s = torch.cat(s_parts, dim=0)
            all_v = torch.cat(v_parts, dim=0)
            all_s_aug = torch.cat([all_s, nl[h : h + 1]], dim=0)
            w = torch.softmax(all_s_aug, dim=0)[:-1]
            out[h] = torch.matmul(w, all_v)

        self.last_slots_eval = tot_slots_eval
        return out.to(q.dtype), tot_eval, tot_caps

    @torch.no_grad()
    def query_bruteforce(self, q: torch.Tensor, ep_scale: torch.Tensor, null_logit: torch.Tensor) -> torch.Tensor:
        """Vectorized exact brute-force reference over all stored slots for parity checks."""
        if self.total_slots == 0:
            return torch.zeros(self.H, self.Dv, device=q.device, dtype=q.dtype)
        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        es = ep_scale.float()
        nl = null_logit.float()
        out = torch.zeros(self.H, self.Dv, device=q.device, dtype=torch.float32)
        slot_ar = self._slot_arange
        for h in range(self.H):
            C = self.n_caps[h]
            if C == 0:
                continue
            mask = slot_ar < self.counts[h][:C].unsqueeze(1)
            sc = es[h] * torch.matmul(self.keys[h][:C], qf[h]) + self.log_surv[h][:C]
            sc = sc.masked_fill(~mask, float("-inf")).reshape(-1)
            all_v = self.vals[h][:C].reshape(-1, self.Dv)
            w = torch.softmax(torch.cat([sc, nl[h : h + 1]], dim=0), dim=0)[:-1]
            out[h] = torch.matmul(w, all_v)
        return out.to(q.dtype)


def self_check() -> None:
    torch.manual_seed(0)
    ub_viol = 0
    max_par_err = 0.0
    last_se = 0
    for dk in (8, 32, 48, 64):
        idx = SphericalCapIndex(n_heads=2, d_k=dk, d_v=dk, max_cap_size=16, split_cos_thresh=0.55)
        centers = F.normalize(torch.randn(2, 8, dk), dim=-1)
        for t in range(128):
            if t % 3 == 0:
                k = F.normalize(centers[:, t % 8] + 0.15 * torch.randn(2, dk), dim=-1)
            else:
                k = F.normalize(torch.randn(2, dk), dim=-1)
            idx.append_slot(k, torch.randn(2, dk), 0.95, 12.0, 0.75, prune_writes=True)
        es = torch.full((2,), 10.0)
        nl = torch.full((2,), 0.5)
        for t in range(40):
            q = (
                F.normalize(centers[:, t % 8] + 0.1 * torch.randn(2, dk), dim=-1)
                if t % 2 == 0
                else F.normalize(torch.randn(2, dk), dim=-1)
            )
            ubs = idx.block_upper_bounds(q)
            for h in range(2):
                C = idx.n_caps[h]
                mask = idx._slot_arange < idx.counts[h][:C].unsqueeze(1)
                dots = torch.matmul(idx.keys[h][:C], q[h]).masked_fill(~mask, float("-inf"))
                true_max = dots.max(dim=1).values
                ub_viol += int((ubs[h] + 1e-6 < true_max).sum().item())
            op, _, _ = idx.query_pruned(q, es, nl, margin_logits=16.0)
            last_se = idx.last_slots_eval
            ob = idx.query_bruteforce(q, es, nl)
            max_par_err = max(max_par_err, float((op - ob).abs().max().item()))
    assert ub_viol == 0, f"SphericalCap UB violations: {ub_viol}"
    assert max_par_err < 1e-5, f"SphericalCap parity error: {max_par_err}"
    assert last_se > 0, "Expected non-zero last_slots_eval"

    # Verify strong pruning on clustered d_k=32 keys
    idx_c = SphericalCapIndex(n_heads=2, d_k=32, d_v=32, max_cap_size=16, split_cos_thresh=0.65)
    centers = F.normalize(torch.randn(2, 64, 32), dim=-1)
    for t in range(512):
        k = F.normalize(centers[:, t % 64] + 0.08 * torch.randn(2, 32), dim=-1)
        idx_c.append_slot(k, torch.randn(2, 32), 0.95, 12.0, 0.75, prune_writes=True)
    ev, tot = 0, 0
    es = torch.full((2,), 32.0)
    nl = torch.full((2,), 0.5)
    for t in range(32):
        q = F.normalize(centers[:, t] + 0.05 * torch.randn(2, 32), dim=-1)
        _, e1, t1 = idx_c.query_pruned(q, es, nl, margin_logits=12.0)
        ev += e1
        tot += t1
    pruned_pct = 100.0 * (1.0 - ev / max(tot, 1))
    assert pruned_pct > 50.0, f"Expected >50% pruning on clustered d_k=32, got {pruned_pct:.1f}%"
    print(
        f"spherical_index.self_check PASSED | UB_violations=0 | parity_err={max_par_err:.2e} | "
        f"clustered_d32_pruned={pruned_pct:.1f}%"
    )


if __name__ == "__main__":
    self_check()
