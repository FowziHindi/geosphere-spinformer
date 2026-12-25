"""Phase 4 Track 4C: 3:1 Hybrid TrueDense-k1 (RMSNorm, k=1) + Nonlinear Oblique-Sphere Riemannian-TTT.

Combines fast linear-time TrueDense-k1 layers with a minority of nonlinear SwiGLU fast-weight
Riemannian-TTT layers to capture most of TTT's 4x-8x Overwrite MQAR jump at <2x training cost.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_v7_audit import CleanKroneckerBlock
from models import RMSNorm
from riemannian_ttt import RiemannianTTTBlock


class HybridTrueDenseTTT(nn.Module):
    """Mixed stack: linear TrueDense-k1 blocks + nonlinear Riemannian-TTT block(s) at `ttt_layers`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 368,
        n_heads: int = 8,
        n_layers: int = 6,
        ttt_layers: tuple[int, ...] = (3,),
        d_sphere: int = 23,
        ttt_expand: float = 2.0,
        ff_expand: float = 1.60,
        chunk_size: int = 32,
        conv_k: int = 4,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert d_model % d_sphere == 0 and d_sphere >= 2
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ttt_layers = tuple(ttt_layers)
        self.d_sphere = d_sphere
        self.n_spheres = d_model // d_sphere
        self.rms_scale = math.sqrt(d_sphere)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        blocks = []
        for idx in range(n_layers):
            if idx in self.ttt_layers:
                blocks.append(
                    RiemannianTTTBlock(
                        n_groups=d_model, k_factor=1, n_heads=n_heads, d_sphere=d_sphere,
                        ttt_expand=ttt_expand, ff_expand=ff_expand, chunk_size=chunk_size,
                        conv_k=conv_k, use_lag1=True,
                    )
                )
            else:
                blocks.append(
                    CleanKroneckerBlock(
                        n_groups=d_model, k_factor=1, n_heads=n_heads, ff_expand=ff_expand,
                        chunk_size=chunk_size, conv_k=conv_k, use_lag1=True, silu_conv=False,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def readout_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        return self.head(flat)

    def forward(
        self,
        x: torch.Tensor,
        n_loops=None,
        return_extras: bool = False,
        stream_state: list | None = None,
        freeze_fast_weights: bool = False,
    ):
        B, T = x.shape
        h = self.tok_emb(x)
        if T == 0:
            out = self.norm(h)
            logits = self.readout_from_flat(out)
            if stream_state is not None:
                return logits, stream_state
            zero = logits.new_tensor(0.0)
            return (logits, zero, out, h) if return_extras else (logits, zero)

        new_state = list(stream_state) if stream_state is not None else None
        for idx, blk in enumerate(self.blocks):
            if idx in self.ttt_layers:
                # Project Euclidean residual onto unit spheres (unit-RMS <-> unit-norm), step TTT, map back!
                hs = h.reshape(B, T, self.n_spheres, self.d_sphere)
                r_norm = hs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                m_in = (hs / r_norm).reshape(B, T, 1, self.d_model)
                if new_state is not None and new_state[idx] is not None:
                    ttt_st, hist_in = new_state[idx]
                else:
                    ttt_st, hist_in = None, None
                m_out, ttt_out, hist_out = blk(
                    m_in,
                    ttt_state=ttt_st,
                    hist_in=hist_in,
                    freeze_fast_weights=freeze_fast_weights,
                )
                if new_state is not None:
                    new_state[idx] = (ttt_out, hist_out)
                h = (m_out.reshape(B, T, self.n_spheres, self.d_sphere) * self.rms_scale).reshape(B, T, self.d_model)
            else:
                h = blk(h)

        out = self.norm(h)
        logits = self.readout_from_flat(out)
        if new_state is not None:
            return logits, new_state
        zero = torch.tensor(0.0, device=x.device, dtype=logits.dtype)
        return (logits, zero, out, h) if return_extras else (logits, zero)


def self_check():
    torch.manual_seed(0)
    m = HybridTrueDenseTTT(vocab_size=32, d_model=32, n_heads=4, n_layers=3, ttt_layers=(1,), d_sphere=8, chunk_size=16)
    m.eval()
    with torch.no_grad():
        for T in (0, 1, 2, 3, 25):
            x = torch.randint(0, 32, (2, T))
            lg, _ = m(x)
            assert lg.shape == (2, T, 32) and (T == 0 or torch.isfinite(lg).all())
        x1 = torch.randint(0, 32, (2, 24))
        x2 = x1.clone()
        x2[:, 12:] = (x2[:, 12:] + 1) % 32
        l1, _ = m(x1)
        l2, _ = m(x2)
        cdiff = (l1[:, :12] - l2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"HybridTrueDenseTTT causality leak: {cdiff}"

        # 2-segment streaming carry check
        st = [None] * m.n_layers
        ls1, st = m(x1[:, :12], stream_state=st)
        ls2, st = m(x1[:, 12:], stream_state=st)
        assert torch.isfinite(ls1).all() and torch.isfinite(ls2).all()
        max_norm_err = 0.0
        for idx in m.ttt_layers:
            ttt_st, _ = st[idx]
            Wg, Wu, Wd_aug, _, _, _ = ttt_st
            for w in (Wg, Wu, Wd_aug):
                max_norm_err = max(max_norm_err, (w.norm(dim=-1) - 1.0).abs().max().item())
        assert max_norm_err < 1e-5, f"Fast-weight norm drift: {max_norm_err}"
    m.train()
    lg, _ = m(x1)
    lg.pow(2).mean().backward()
    for nm, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {nm}"
    print(f"hybrid_ttt.self_check PASSED | causal={cdiff:.2e} | stream_norm_err={max_norm_err:.2e}")


if __name__ == "__main__":
    self_check()
