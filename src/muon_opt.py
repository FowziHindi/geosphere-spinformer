"""Dual-Manifold Optimizer (Muon + AdamW) & Extreme Sub-4-Bit Quantization Helpers (Q3/Q2/Q1.58 LS).

Muon applies 5-step Newton-Schulz polar orthogonalization to 2D hidden weight updates while
routing embeddings, readout heads, and 1D/3D parameters to standard AdamW.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz iteration approximating polar factor U V^T of 2D matrix G."""
    assert G.ndim == 2, f"Newton-Schulz requires 2D tensor, got shape {tuple(G.shape)}"
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (2D hidden weights) + AdamW (embeddings, heads, 1D/non-2D params) optimizer.

    Uses RMS-matched Muon step scaling (0.2 * sqrt(max(m, n))) from Keller Jordan / Moonlight
    so Muon LR is calibrated similarly across aspect ratios.
    """

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.02,
        lr_adamw: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-2,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_emb_or_head = any(k in name for k in ("tok_emb", "head", "emb", "lm_head"))
            if p.ndim == 2 and not is_emb_or_head and min(p.shape) >= 16:
                muon_params.append(p)
            else:
                adam_params.append(p)

        groups = [
            {"params": muon_params, "use_muon": True, "lr": lr_muon, "momentum": momentum, "weight_decay": weight_decay, "ns_steps": ns_steps},
            {"params": adam_params, "use_muon": False, "lr": lr_adamw, "betas": betas, "eps": eps, "weight_decay": weight_decay},
        ]
        super().__init__(groups, {})
        self.n_muon_tensors = len(muon_params)
        self.n_adam_tensors = len(adam_params)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            if group["use_muon"]:
                lr = group["lr"]
                mu = group["momentum"]
                wd = group["weight_decay"]
                ns = group["ns_steps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mu).add_(g)
                    # Nesterov lookahead before polar orthogonalization
                    g_orth = newtonschulz5(g.add(buf, alpha=mu), steps=ns)
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(g_orth, alpha=-lr * scale)
            else:
                lr = group["lr"]
                b1, b2 = group["betas"]
                eps = group["eps"]
                wd = group["weight_decay"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** st["step"]
                    bc2 = 1.0 - b2 ** st["step"]
                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(eps), value=-lr)
        return loss


def quantize_q2_symmetric_ls(t: torch.Tensor, block_size: int = 32, n_iters: int = 4) -> torch.Tensor:
    """True 2-bit (4 symmetric mid-rise levels {-3, -1, +1, +3}) Gauss-Markov LS quantization."""
    orig_shape = t.shape
    flat = t.reshape(-1).float()
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    s = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 3.0
    for _ in range(n_iters):
        # Snap to nearest odd integer in {-3, -1, +1, +3}
        q = (2.0 * torch.floor(blocks / (2.0 * s)) + 1.0).clamp(-3.0, 3.0)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)
    s_eff = s.half().float().clamp_min(1e-8)
    q = (2.0 * torch.floor(blocks / (2.0 * s_eff)) + 1.0).clamp(-3.0, 3.0)
    return (q * s_eff).view(-1)[:n].view(orig_shape).to(t.dtype)


def quantize_ternary_ls(t: torch.Tensor, block_size: int = 32, n_iters: int = 4) -> torch.Tensor:
    """1.58-bit ternary ({-1, 0, +1}) Gauss-Markov LS quantization per sub-block-32."""
    orig_shape = t.shape
    flat = t.reshape(-1).float()
    n = flat.numel()
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    s = blocks.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    for _ in range(n_iters):
        q = (blocks / s).round().clamp(-1.0, 1.0)
        denom = (q * q).sum(dim=-1, keepdim=True)
        s_ls = (blocks * q).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8)
        s = torch.where(denom > 0.5, s_ls.abs().clamp_min(1e-8), s)
    s_eff = s.half().float().clamp_min(1e-8)
    q = (blocks / s_eff).round().clamp(-1.0, 1.0)
    return (q * s_eff).view(-1)[:n].view(orig_shape).to(t.dtype)


@torch.no_grad()
def measure_weight_outlier_ratio(model: nn.Module) -> float:
    """Mean max|W|/rms(W) across hidden 2D weight matrices (excludes tok_emb/head)."""
    ratios = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and not any(k in name for k in ("tok_emb", "head")):
            rms = p.float().pow(2).mean().sqrt().clamp_min(1e-8)
            ratios.append((p.float().abs().max() / rms).item())
    return round(sum(ratios) / max(len(ratios), 1), 2)


def self_check():
    torch.manual_seed(0)
    G = torch.randn(64, 32)
    U = newtonschulz5(G, steps=5)
    sv = torch.linalg.svdvals(U)
    assert sv.min().item() > 0.65 and sv.max().item() < 1.35, f"Bad NS5 singular values: {sv.min()}..{sv.max()}"

    # Check Q2 symmetric uses strictly 4 levels and ternary uses strictly 3 levels per block
    w = torch.randn(4, 32)
    wq2 = quantize_q2_symmetric_ls(w)
    wt = quantize_ternary_ls(w)
    assert torch.isfinite(wq2).all() and torch.isfinite(wt).all()
    assert len(torch.unique(wq2[0])) <= 4, f"Q2 had >4 levels: {torch.unique(wq2[0])}"
    assert len(torch.unique(wt[0])) <= 3, f"Ternary had >3 levels: {torch.unique(wt[0])}"

    # Check MuonAdamW cleanly partitions a tiny GeoSphereDelta
    from geospin import GeoSphereDelta
    m = GeoSphereDelta(32, 32, 2, 4, d_sphere=8, n_layers=2, ff_expand=1.5)
    opt = MuonAdamW(m, lr_muon=0.02, lr_adamw=3e-3)
    assert opt.n_muon_tensors > 0 and opt.n_adam_tensors > 0
    x = torch.randint(0, 32, (2, 16))
    m(x)[0].pow(2).mean().backward()
    opt.step()
    for name, p in m.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param after MuonAdamW step: {name}"
    print(f"muon_opt.self_check PASSED (NS5 sv={sv.min():.2f}..{sv.max():.2f}, muon_mats={opt.n_muon_tensors}, adam_mats={opt.n_adam_tensors})")


if __name__ == "__main__":
    self_check()
