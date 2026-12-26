"""Phase 6 Track 6.3A: Hadamard-Muon (WHT-32) + Native 1.58-Bit Ternary STE QAT.

Applies an exact, parameter-free, multiplication-free 32x32 Sylvester Walsh-Hadamard transform H_32
aligned to our sub-block-32 quantization grid:
    x @ W^T = (x @ H_32^T) @ (H_32 @ W^T)
Since H_32 is symmetric orthogonal (H_32 = H_32^T, H_32^2 = I_32), rotating both activations and
weights into the Walsh-Hadamard basis is mathematically exact in FP32 while flattening Muon's
coordinate/singular outliers before ternary {-1, 0, +1} least-squares quantization.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from deltaspin import chunked_delta_spin_field
from models import RMSNorm
from muon_opt import quantize_ternary_ls

_WHT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def make_wht32(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    mat = _WHT_CACHE.get(key)
    if mat is not None:
        return mat
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(5):  # 2^5 = 32
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = (H / math.sqrt(32.0)).to(dtype)
    _WHT_CACHE[key] = H
    return H


def wht32(x: torch.Tensor) -> torch.Tensor:
    """Apply normalized 32x32 block-diagonal Sylvester Walsh-Hadamard transform along last dim."""
    d = x.shape[-1]
    assert d % 32 == 0, f"wht32 requires last dim divisible by 32, got {d}"
    H = make_wht32(x.device, x.dtype)
    orig = x.shape
    return torch.matmul(x.view(*orig[:-1], d // 32, 32), H).view(orig)


def ste_ternary_ls(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Straight-through estimator for sub-block-32 ternary {-1, 0, +1} Gauss-Markov LS weights."""
    q = quantize_ternary_ls(w.detach(), block_size=block_size)
    return w + (q - w).detach()


def _qlinear(
    x: torch.Tensor,
    w: torch.Tensor,
    use_hadamard: bool,
    enable_qat: bool,
    force_ternary_eval: bool = False,
    act_qfn=None,
) -> torch.Tensor:
    if use_hadamard:
        xh = wht32(x)
        wh = wht32(w)
    else:
        xh, wh = x, w
    if act_qfn is not None:
        xh = act_qfn(xh)
    if force_ternary_eval:
        wq = quantize_ternary_ls(wh, block_size=32)
    elif enable_qat:
        wq = ste_ternary_ls(wh, block_size=32)
    else:
        wq = wh
    return F.linear(xh, wq)


class HadamardTrueDenseBlock(nn.Module):
    """Exact TrueDense-k1 block with optional WHT-32 Hadamard basis & native Q1.58 ternary QAT."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 8,
        d_ff: int = 512,
        chunk_size: int = 64,
        conv_k: int = 4,
        use_hadamard: bool = False,
        enable_qat: bool = False,
    ):
        super().__init__()
        assert d_model % 32 == 0 and d_ff % 32 == 0, "d_model and d_ff must be exact multiples of 32"
        assert d_model % n_heads == 0
        self.D = d_model
        self.H = n_heads
        self.Dh = d_model // n_heads
        self.d_ff = d_ff
        self.chunk_size = chunk_size
        self.conv_k = conv_k
        self.use_hadamard = use_hadamard
        self.enable_qat = enable_qat
        self.force_ternary_eval = False
        self.act_qfn = None

        self.n1 = RMSNorm(d_model)
        self.conv_taps = nn.Parameter(torch.zeros(conv_k - 1, d_model))
        s = 0.5 / math.sqrt(d_model)
        self.w_qkv = nn.Parameter(torch.randn(3 * d_model, d_model) * s)
        self.w_o = nn.Parameter(torch.randn(d_model, d_model) * s)
        self.w_lag1 = nn.Parameter(torch.randn(d_model, d_model) * (0.25 / math.sqrt(d_model)))

        self.beta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_head.weight)
        self.beta_head.bias.data.copy_(torch.logit(torch.linspace(0.65, 0.995, n_heads)))
        self.eta_head = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.eta_head.weight)
        nn.init.constant_(self.eta_head.bias, -0.7)

        self.n2 = RMSNorm(d_model)
        so = 0.5 / math.sqrt(d_ff)
        self.w_gv = nn.Parameter(torch.randn(2 * d_ff, d_model) * s)
        self.w_ff_o = nn.Parameter(torch.randn(d_model, d_ff) * so)
        self.ff_bias = nn.Parameter(torch.zeros(d_ff))

    def _lin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return _qlinear(x, w, self.use_hadamard, self.enable_qat, self.force_ternary_eval, self.act_qfn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.H, self.Dh
        h = self.n1(x)
        ht = h
        for tau in range(1, self.conv_k):
            if tau < T:
                ht = ht + self.conv_taps[tau - 1].view(1, 1, D) * F.pad(h[:, :-tau], (0, 0, tau, 0), value=0.0)
        beta = torch.sigmoid(self.beta_head(ht)).transpose(1, 2).clamp(0.05, 0.999)
        eta = (2.0 * torch.sigmoid(self.eta_head(ht))).transpose(1, 2).clamp(0.01, 1.99)

        q, k, v = self._lin(ht, self.w_qkv).chunk(3, dim=-1)
        qh = F.normalize(q.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        kh = F.normalize(k.view(B, T, H, Dh).transpose(1, 2), dim=-1, eps=1e-6)
        vh = v.view(B, T, H, Dh).transpose(1, 2)

        o = chunked_delta_spin_field(qh, kh, vh, beta, eta, chunk_size=self.chunk_size)
        o = o.transpose(1, 2).reshape(B, T, D)
        hop = self._lin(o, self.w_o)
        if T > 1:
            hop = hop + self._lin(F.pad(h[:, :-1], (0, 0, 1, 0), value=0.0), self.w_lag1)
        x = x + hop

        u = self.n2(x)
        g, val = self._lin(u, self.w_gv).chunk(2, dim=-1)
        return x + self._lin(F.silu(g + self.ff_bias.view(1, 1, -1)) * val, self.w_ff_o)


class HadamardTrueDenseLM(nn.Module):
    """Exact TrueDense-k1 LM with toggleable WHT-32 Hadamard basis & native Q1.58 ternary QAT."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 512,
        chunk_size: int = 64,
        conv_k: int = 4,
        use_hadamard: bool = False,
        enable_qat: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.use_hadamard = use_hadamard
        self.enable_qat = enable_qat

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                HadamardTrueDenseBlock(d_model, n_heads, d_ff, chunk_size, conv_k, use_hadamard, enable_qat)
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

    def set_quant_mode(self, use_hadamard: bool | None = None, enable_qat: bool | None = None, force_ternary_eval: bool = False, act_qfn=None) -> None:
        if use_hadamard is not None:
            self.use_hadamard = use_hadamard
        if enable_qat is not None:
            self.enable_qat = enable_qat
        for blk in self.blocks:
            if use_hadamard is not None:
                blk.use_hadamard = use_hadamard
            if enable_qat is not None:
                blk.enable_qat = enable_qat
            blk.force_ternary_eval = force_ternary_eval
            blk.act_qfn = act_qfn

    @torch.no_grad()
    def weight_outlier_stats(self) -> tuple[float, float]:
        """Return mean max|W|/rms(W) in plain basis vs WHT-32 Hadamard basis across hidden 2D mats."""
        plain_r, had_r = [], []
        for blk in self.blocks:
            for w in (blk.w_qkv, blk.w_o, blk.w_lag1, blk.w_gv, blk.w_ff_o):
                wf = w.float()
                rp = (wf.abs().max() / wf.pow(2).mean().sqrt().clamp_min(1e-8)).item()
                wh = wht32(wf)
                rh = (wh.abs().max() / wh.pow(2).mean().sqrt().clamp_min(1e-8)).item()
                plain_r.append(rp)
                had_r.append(rh)
        return round(sum(plain_r) / len(plain_r), 3), round(sum(had_r) / len(had_r), 3)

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


def self_check() -> None:
    torch.manual_seed(0)
    # 1. Exact H_32 involution & symmetry
    H = make_wht32(torch.device("cpu"), torch.float32)
    eye = torch.eye(32)
    h_err = (H @ H - eye).abs().max().item()
    sym_err = (H - H.T).abs().max().item()
    assert h_err < 1e-6 and sym_err == 0.0, f"Bad WHT32: err={h_err}, sym={sym_err}"

    # 2. Exact FP32 linear equivalence: F.linear(wht32(x), wht32(W)) == F.linear(x, W)
    x = torch.randn(2, 16, 96)
    W = torch.randn(64, 96)
    id_err = (F.linear(wht32(x), wht32(W)) - F.linear(x, W)).abs().max().item()
    assert id_err < 1e-4, f"WHT32 linear equivalence failed: {id_err}"

    # 3. Strict 3-level ternary quantization per sub-block-32
    wq = ste_ternary_ls(wht32(W), block_size=32)
    assert len(torch.unique(wq[0, :32])) <= 3

    # 4. Full model identity, causality, and finite STE grads
    m_plain = HadamardTrueDenseLM(32, d_model=64, n_heads=4, n_layers=2, d_ff=96, chunk_size=16, use_hadamard=False, enable_qat=False)
    m_had = HadamardTrueDenseLM(32, d_model=64, n_heads=4, n_layers=2, d_ff=96, chunk_size=16, use_hadamard=True, enable_qat=False)
    m_had.load_state_dict(m_plain.state_dict())
    xt = torch.randint(0, 32, (2, 24))
    with torch.no_grad():
        lp, _ = m_plain(xt)
        lh, _ = m_had(xt)
        m_id = (lp - lh).abs().max().item()
        assert m_id < 1e-4, f"Model WHT32 identity mismatch: {m_id}"
        xt2 = xt.clone()
        xt2[:, 12:] = (xt2[:, 12:] + 1) % 32
        m_had.set_quant_mode(use_hadamard=True, enable_qat=True)
        lc1, _ = m_had(xt)
        lc2, _ = m_had(xt2)
        cdiff = (lc1[:, :12] - lc2[:, :12]).abs().max().item()
        assert cdiff < 1e-5, f"Hadamard QAT causality leak: {cdiff}"

    m_had.train()
    m_had.set_quant_mode(use_hadamard=True, enable_qat=True)
    m_had(xt)[0].pow(2).mean().backward()
    for nm, p in m_had.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad HadamardTD.{nm}"
    sw_p, sw_h = m_had.weight_outlier_stats()
    print(f"hadamard_quant.self_check PASSED | h_err={h_err:.2e} | lin_eq={id_err:.2e} | model_eq={m_id:.2e} | causal={cdiff:.2e} | Sw={sw_p}->{sw_h}")


if __name__ == "__main__":
    self_check()
