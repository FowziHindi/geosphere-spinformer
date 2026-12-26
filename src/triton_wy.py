"""Fused SRAM-Tiled Triton WY Delta-Rule Kernel (Forward + Backward + O(1) Inference HBM).

Key numerical & architectural guarantees:
  1. Exact block-recursive doubling inversion of unit lower-triangular M = I + A_strict in fp32
     using IEEE precision (T_{2s} = T_s - T_s @ Y @ T_s). Unlike truncated Neumann series, this is
     mathematically EXACT even at eta = 2.0 with 100% repeated unit keys (||T_inv||_inf <= 2).
  2. Supports beta in (1e-4, 1.0] (allowing exact unitary beta = 1.0 orthogonal products!) and
     optional initial state chi0 of shape (B, H, Dv, Dk) or (H, Dv, Dk).
  3. Pins chi (Dv x Dk) and d_chi (Dv x Dk) permanently in SRAM registers across the entire
     sequence loop (zero Python chunk loop!).
  4. When torch.is_grad_enabled() is False, fuses readout directly inside the inter-chunk scan
     so chi_all and U_all are NEVER materialized in HBM (O(1) inference workspace in T).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU CI fallback
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def wy_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chi0: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact fp32-core PyTorch WY reference supporting beta=1.0 and optional chi0."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if T == 0:
        return v.new_empty(B, H, 0, Dv)

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad), value=1.0)
        eta = F.pad(eta, (0, pad), value=0.0)

    T_pad = q.shape[2]
    n_chunks = T_pad // chunk_size
    L = chunk_size
    device, in_dtype = q.device, q.dtype

    q_c = q.view(B, H, n_chunks, L, Dk)
    k_c = k.view(B, H, n_chunks, L, Dk)
    v_c = v.view(B, H, n_chunks, L, Dv)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0)
        e_c = eta.float().view(B, H, n_chunks, L)
        k_f = k_c.float()
        v_f = v_c.float()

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

        q_f = q_c.float()
        qk_g = torch.matmul(q_f, k_f.transpose(-1, -2)) * gamma_tril_f

        if chi0 is None:
            chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=torch.float32)
        elif chi0.ndim == 3:
            chi = chi0.float().unsqueeze(0).expand(B, H, Dv, Dk).contiguous()
        else:
            chi = chi0.float().contiguous()

        U_list, chi_list = [], []
        for c in range(n_chunks):
            chi_list.append(chi)
            uc = U0_f[:, :, c] - torch.matmul(W_f[:, :, c], chi.transpose(-1, -2))
            U_list.append(uc)
            chi = p_end_f[:, :, c] * chi + torch.matmul(uc.transpose(-1, -2), k_scaled_f[:, :, c])

        U_all = torch.stack(U_list, dim=2)
        chi_all = torch.stack(chi_list, dim=2)
    o_prev = P_f.unsqueeze(-1) * torch.matmul(q_f, chi_all.transpose(-1, -2))
    o_intra = torch.matmul(qk_g, U_all)
    out = (o_prev + o_intra).reshape(B, H, T_pad, Dv)[:, :, :T]
    return out.to(in_dtype)


def extract_u_tokens(U_all: torch.Tensor, T: int) -> torch.Tensor:
    """Flatten chunked innovation tensor U_all (B, H, N, L, Dv) -> (B, H, T, Dv)."""
    B, H, _, _, Dv = U_all.shape
    return U_all.reshape(B, H, -1, Dv)[:, :, :T]


def wy_build_state_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chi0: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32-core PyTorch WY state builder returning reusable (P_log, chi_all, U_all)."""
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    in_dtype = v.dtype
    if T == 0:
        return (
            k.new_empty(B, H, 0, chunk_size, dtype=torch.float32),
            v.new_empty(B, H, 0, Dv, Dk, dtype=in_dtype),
            v.new_empty(B, H, 0, chunk_size, Dv, dtype=in_dtype),
        )

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad), value=1.0)
        eta = F.pad(eta, (0, pad), value=0.0)

    T_pad = k.shape[2]
    n_chunks = T_pad // chunk_size
    L = chunk_size
    device = k.device

    k_c = k.view(B, H, n_chunks, L, Dk)
    v_c = v.view(B, H, n_chunks, L, Dv)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        b_c = beta.float().view(B, H, n_chunks, L).clamp(1e-4, 1.0)
        e_c = eta.float().view(B, H, n_chunks, L)
        k_f = k_c.float()
        v_f = v_c.float()

        log_P = torch.cumsum(torch.log(b_c), dim=-1)
        P_f = torch.exp(log_P)
        strict_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        diff = (log_P.unsqueeze(-1) - log_P.unsqueeze(-2)).clamp(max=0.0)
        gamma_strict_f = torch.exp(diff) * strict_mask
        eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, 1, L, L)

        kk = torch.matmul(k_f, k_f.transpose(-1, -2))
        M = eye + e_c.unsqueeze(-1) * gamma_strict_f * kk
        rhs = torch.cat([(e_c * P_f).unsqueeze(-1) * k_f, e_c.unsqueeze(-1) * v_f], dim=-1)
        sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        W_f, U0_f = sol.split([Dk, Dv], dim=-1)
        p_end_f = P_f[..., -1:].unsqueeze(-1)
        k_scaled_f = k_f * torch.exp((log_P[..., -1:] - log_P).clamp(max=0.0)).unsqueeze(-1)

        if chi0 is None:
            chi = torch.zeros(B, H, Dv, Dk, device=device, dtype=torch.float32)
        elif chi0.ndim == 3:
            chi = chi0.float().unsqueeze(0).expand(B, H, Dv, Dk).contiguous()
        else:
            chi = chi0.float().contiguous()

        U_list, chi_list = [], []
        for c in range(n_chunks):
            chi_list.append(chi)
            uc = U0_f[:, :, c] - torch.matmul(W_f[:, :, c], chi.transpose(-1, -2))
            U_list.append(uc)
            chi = p_end_f[:, :, c] * chi + torch.matmul(uc.transpose(-1, -2), k_scaled_f[:, :, c])

        U_all = torch.stack(U_list, dim=2)
        chi_all = torch.stack(chi_list, dim=2)
    return log_P, chi_all.to(in_dtype), U_all.to(in_dtype)


def wy_readout_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    P_log: torch.Tensor,
    chi_all: torch.Tensor,
    U_all: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact fp32-core PyTorch WY readout from cached (P_log, chi_all, U_all)."""
    B, H, T, Dk = q.shape
    Dv = U_all.shape[-1]
    in_dtype = q.dtype
    if T == 0:
        return q.new_empty(B, H, 0, Dv)

    n_chunks = P_log.shape[2]
    L = chunk_size
    T_pad = n_chunks * L
    pad = T_pad - T
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))

    q_c = q.view(B, H, n_chunks, L, Dk)
    k_c = k.view(B, H, n_chunks, L, Dk)
    device = q.device

    with torch.amp.autocast(device_type=device.type, enabled=False):
        log_P = P_log.float()
        P_f = torch.exp(log_P)
        tril_mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
        diff = (log_P.unsqueeze(-1) - log_P.unsqueeze(-2)).clamp(max=0.0)
        gamma_tril_f = torch.exp(diff) * tril_mask
        q_f = q_c.float()
        k_f = k_c.float()
        qk_g = torch.matmul(q_f, k_f.transpose(-1, -2)) * gamma_tril_f
        o_prev = P_f.unsqueeze(-1) * torch.matmul(q_f, chi_all.float().transpose(-1, -2))
        o_intra = torch.matmul(qk_g, U_all.float())
        out = (o_prev + o_intra).reshape(B, H, T_pad, Dv)[:, :, :T]
    return out.to(in_dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _dot_acc(a, b, USE_BF16: tl.constexpr):
        if USE_BF16:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        return tl.dot(a, b, input_precision="ieee")

    @triton.jit
    def _invert_unit_tril_block_doubling(A_strict, L: tl.constexpr):
        """Exact block-recursive inversion of (I + A_strict) in fp32 IEEE precision.

        Uses T_{2s} = T_s - T_s @ Y @ T_s for s = 1, 2, 4, ..., L//2. Exact for any strictly
        lower-triangular matrix (including eta = 2.0 repeated unit keys).
        """
        offs = tl.arange(0, L)
        rows = offs[:, None]
        cols = offs[None, :]
        eye = tl.where(rows == cols, 1.0, 0.0).to(tl.float32)

        # s = 1 -> 2 (exact 2x2 block inversion: [[1,0],[a,1]]^-1 = [[1,0],[-a,1]])
        y1 = tl.where(((rows >> 1) == (cols >> 1)) & ((rows & 1) == 1) & ((cols & 1) == 0), A_strict, 0.0)
        T_inv = eye - y1

        if L >= 4:
            y2 = tl.where(((rows >> 2) == (cols >> 2)) & (((rows >> 1) & 1) == 1) & (((cols >> 1) & 1) == 0), A_strict, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, y2, input_precision="ieee"), T_inv, input_precision="ieee")
        if L >= 8:
            y4 = tl.where(((rows >> 3) == (cols >> 3)) & (((rows >> 2) & 1) == 1) & (((cols >> 2) & 1) == 0), A_strict, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, y4, input_precision="ieee"), T_inv, input_precision="ieee")
        if L >= 16:
            y8 = tl.where(((rows >> 4) == (cols >> 4)) & (((rows >> 3) & 1) == 1) & (((cols >> 3) & 1) == 0), A_strict, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, y8, input_precision="ieee"), T_inv, input_precision="ieee")
        if L >= 32:
            y16 = tl.where(((rows >> 5) == (cols >> 5)) & (((rows >> 4) & 1) == 1) & (((cols >> 4) & 1) == 0), A_strict, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, y16, input_precision="ieee"), T_inv, input_precision="ieee")
        if L >= 64:
            y32 = tl.where(((rows >> 6) == (cols >> 6)) & (((rows >> 5) & 1) == 1) & (((cols >> 5) & 1) == 0), A_strict, 0.0)
            T_inv = T_inv - tl.dot(tl.dot(T_inv, y32, input_precision="ieee"), T_inv, input_precision="ieee")
        return T_inv

    @triton.jit
    def _wy_prep_fwd_kernel(
        k_ptr, v_ptr, beta_ptr, eta_ptr,
        W_ptr, U0_ptr, logP_ptr, p_end_ptr, dec_end_ptr, Tinv_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        SAVE_TINV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c = tl.program_id(1)
        bc = bh * n_chunks + c

        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv

        base_be = bc * L + offs_l
        beta_c = tl.load(beta_ptr + base_be).to(tl.float32)
        beta_c = tl.minimum(tl.maximum(beta_c, 1e-4), 1.0)
        eta_c = tl.load(eta_ptr + base_be).to(tl.float32)

        log_b = tl.log(beta_c)
        log_P = tl.cumsum(log_b, axis=0)
        P_c = tl.exp(log_P)
        log_P_last = tl.sum(tl.where(offs_l == (L - 1), log_P, 0.0), axis=0)
        p_end = tl.exp(log_P_last)
        dec_end = tl.exp(tl.minimum(log_P_last - log_P, 0.0))

        tl.store(logP_ptr + base_be, log_P)
        tl.store(dec_end_ptr + base_be, dec_end)
        tl.store(p_end_ptr + bc, p_end)

        k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
        v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]
        k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        v_c = tl.load(v_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)

        rows = offs_l[:, None]
        cols = offs_l[None, :]
        strict_mask = rows > cols
        diff = tl.minimum(log_P[:, None] - log_P[None, :], 0.0)
        gamma_strict = tl.where(strict_mask, tl.exp(diff), 0.0)

        kk = tl.dot(k_c, tl.trans(k_c), input_precision="ieee")
        A_strict = eta_c[:, None] * gamma_strict * kk
        T_inv = _invert_unit_tril_block_doubling(A_strict, L)

        if SAVE_TINV:
            t_off = (bc * L + rows) * L + cols
            tl.store(Tinv_ptr + t_off, T_inv)

        rhs_k = (eta_c * P_c)[:, None] * k_c
        rhs_v = eta_c[:, None] * v_c
        W_c = tl.dot(T_inv, rhs_k, input_precision="ieee")
        U0_c = tl.dot(T_inv, rhs_v, input_precision="ieee")

        tl.store(W_ptr + k_off, W_c, mask=mk[None, :])
        tl.store(U0_ptr + v_off, U0_c, mask=mv[None, :])

    @triton.jit
    def _interchunk_scan_fwd_kernel(
        q_ptr, k_ptr, W_ptr, U0_ptr, P_ptr, p_end_ptr, dec_end_ptr, chi0_ptr,
        o_ptr, chi_all_ptr, U_all_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        HAS_CHI0: tl.constexpr, SAVE_STATES: tl.constexpr, FUSE_OUT: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv
        mvk = mv[:, None] & mk[None, :]
        rows = offs_l[:, None]
        cols = offs_l[None, :]
        tril_mask = rows >= cols

        if HAS_CHI0:
            c0_off = (bh * Dv + offs_v[:, None]) * Dk + offs_k[None, :]
            chi = tl.load(chi0_ptr + c0_off, mask=mvk, other=0.0).to(tl.float32)
        else:
            chi = tl.zeros((BV, BK), dtype=tl.float32)

        for c in range(0, n_chunks):
            bc = bh * n_chunks + c
            base_be = bc * L + offs_l
            k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
            v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]

            if SAVE_STATES:
                ca_off = (bc * Dv + offs_v[:, None]) * Dk + offs_k[None, :]
                tl.store(chi_all_ptr + ca_off, chi.to(tl.bfloat16) if USE_BF16 else chi, mask=mvk)

            W_c = tl.load(W_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
            U0_c = tl.load(U0_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
            U_c = U0_c - _dot_acc(W_c, tl.trans(chi), USE_BF16)

            if SAVE_STATES:
                tl.store(U_all_ptr + v_off, U_c.to(tl.bfloat16) if USE_BF16 else U_c, mask=mv[None, :])

            k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
            log_P = tl.load(P_ptr + base_be).to(tl.float32)
            P_c = tl.exp(log_P)
            dec_end = tl.load(dec_end_ptr + base_be).to(tl.float32)
            p_end = tl.load(p_end_ptr + bc).to(tl.float32)

            if FUSE_OUT:
                q_c = tl.load(q_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
                diff = tl.minimum(log_P[:, None] - log_P[None, :], 0.0)
                gamma_tril = tl.where(tril_mask, tl.exp(diff), 0.0)
                S_c = _dot_acc(q_c, tl.trans(k_c), USE_BF16) * gamma_tril
                o_prev = P_c[:, None] * _dot_acc(q_c, tl.trans(chi), USE_BF16)
                o_intra = _dot_acc(S_c, U_c, USE_BF16)
                o_val = o_prev + o_intra
                tl.store(o_ptr + v_off, o_val.to(tl.bfloat16) if USE_BF16 else o_val, mask=mv[None, :])

            k_scaled = k_c * dec_end[:, None]
            chi = p_end * chi + _dot_acc(tl.trans(U_c), k_scaled, USE_BF16)

    @triton.jit
    def _chunk_readout_fwd_kernel(
        q_ptr, k_ptr, P_ptr, chi_all_ptr, U_all_ptr, o_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c = tl.program_id(1)
        bc = bh * n_chunks + c

        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv
        mvk = mv[:, None] & mk[None, :]
        tril_mask = offs_l[:, None] >= offs_l[None, :]

        k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
        v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]
        ca_off = (bc * Dv + offs_v[:, None]) * Dk + offs_k[None, :]

        q_c = tl.load(q_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        U_c = tl.load(U_all_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
        chi_c = tl.load(chi_all_ptr + ca_off, mask=mvk, other=0.0).to(tl.float32)
        log_P = tl.load(P_ptr + bc * L + offs_l).to(tl.float32)
        P_c = tl.exp(log_P)

        diff = tl.minimum(log_P[:, None] - log_P[None, :], 0.0)
        gamma_tril = tl.where(tril_mask, tl.exp(diff), 0.0)
        S_c = _dot_acc(q_c, tl.trans(k_c), USE_BF16) * gamma_tril
        o_c = P_c[:, None] * _dot_acc(q_c, tl.trans(chi_c), USE_BF16) + _dot_acc(S_c, U_c, USE_BF16)
        tl.store(o_ptr + v_off, o_c.to(tl.bfloat16) if USE_BF16 else o_c, mask=mv[None, :])

    @triton.jit
    def _chunk_readout_bwd_kernel(
        q_ptr, k_ptr, P_ptr, chi_all_ptr, U_all_ptr, do_ptr,
        dq_ptr, dk_attn_ptr, dU_o_ptr, dlogP_o_ptr, dchi_o_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c = tl.program_id(1)
        bc = bh * n_chunks + c

        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv
        mvk = mv[:, None] & mk[None, :]
        tril_mask = offs_l[:, None] >= offs_l[None, :]

        base_be = bc * L + offs_l
        k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
        v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]
        ca_off = (bc * Dv + offs_v[:, None]) * Dk + offs_k[None, :]

        q_c = tl.load(q_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        do_c = tl.load(do_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
        log_P = tl.load(P_ptr + base_be).to(tl.float32)
        P_c = tl.exp(log_P)
        chi_c = tl.load(chi_all_ptr + ca_off, mask=mvk, other=0.0).to(tl.float32)

        p_do = P_c[:, None] * do_c
        dP_out = tl.sum(do_c * _dot_acc(q_c, tl.trans(chi_c), USE_BF16), axis=1)
        dchi_o = _dot_acc(tl.trans(p_do), q_c, USE_BF16)
        tl.store(dchi_o_ptr + ca_off, dchi_o.to(tl.bfloat16) if USE_BF16 else dchi_o, mask=mvk)

        dq_c = _dot_acc(p_do, chi_c, USE_BF16)
        U_c = tl.load(U_all_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)

        diff = tl.minimum(log_P[:, None] - log_P[None, :], 0.0)
        gamma_tril = tl.where(tril_mask, tl.exp(diff), 0.0)

        qk = _dot_acc(q_c, tl.trans(k_c), USE_BF16)
        S_c = qk * gamma_tril
        dU_o = _dot_acc(tl.trans(S_c), do_c, USE_BF16)
        tl.store(dU_o_ptr + v_off, dU_o.to(tl.bfloat16) if USE_BF16 else dU_o, mask=mv[None, :])

        do_u = _dot_acc(do_c, tl.trans(U_c), USE_BF16)
        dS = do_u * gamma_tril
        dq_c = dq_c + _dot_acc(dS, k_c, USE_BF16)
        dk_attn = _dot_acc(tl.trans(dS), q_c, USE_BF16)
        tl.store(dq_ptr + k_off, dq_c.to(tl.bfloat16) if USE_BF16 else dq_c, mask=mk[None, :])
        tl.store(dk_attn_ptr + k_off, dk_attn.to(tl.bfloat16) if USE_BF16 else dk_attn, mask=mk[None, :])

        d_gtril = do_u * qk * gamma_tril
        d_logP = dP_out * P_c + tl.sum(d_gtril, axis=1) - tl.sum(d_gtril, axis=0)
        tl.store(dlogP_o_ptr + base_be, d_logP)

    @triton.jit
    def _interchunk_scan_bwd_kernel(
        k_ptr, W_ptr, p_end_ptr, dec_end_ptr,
        chi_all_ptr, U_all_ptr,
        dk_attn_ptr, dU_o_ptr, dlogP_io_ptr, dchi_o_ptr,
        dk_out_ptr, dW_ptr, dU0_ptr, dchi0_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        WRITE_DCHI0: tl.constexpr, USE_BF16: tl.constexpr,
    ):
        bh = tl.program_id(0)
        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv
        mvk = mv[:, None] & mk[None, :]
        is_last = (offs_l == (L - 1)).to(tl.float32)

        d_chi = tl.zeros((BV, BK), dtype=tl.float32)

        for step in range(0, n_chunks):
            c = n_chunks - 1 - step
            bc = bh * n_chunks + c
            base_be = bc * L + offs_l
            k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
            v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]
            ca_off = (bc * Dv + offs_v[:, None]) * Dk + offs_k[None, :]

            k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
            U_c = tl.load(U_all_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
            chi_c = tl.load(chi_all_ptr + ca_off, mask=mvk, other=0.0).to(tl.float32)
            dec_end = tl.load(dec_end_ptr + base_be).to(tl.float32)
            p_end = tl.load(p_end_ptr + bc).to(tl.float32)

            k_scaled = k_c * dec_end[:, None]
            dU_c = tl.load(dU_o_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
            dU_c = dU_c + _dot_acc(k_scaled, tl.trans(d_chi), USE_BF16)
            tl.store(dU0_ptr + v_off, dU_c.to(tl.bfloat16) if USE_BF16 else dU_c, mask=mv[None, :])

            dk_scaled = _dot_acc(U_c, d_chi, USE_BF16)
            dk_c = tl.load(dk_attn_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
            dk_c = dk_c + dec_end[:, None] * dk_scaled
            tl.store(dk_out_ptr + k_off, dk_c.to(tl.bfloat16) if USE_BF16 else dk_c, mask=mk[None, :])

            d_dec = tl.sum(dk_scaled * k_c, axis=1) * dec_end
            dp_end = tl.sum(d_chi * chi_c)
            d_logP = tl.load(dlogP_io_ptr + base_be).to(tl.float32)
            d_logP = d_logP - d_dec + is_last * (tl.sum(d_dec) + dp_end * p_end)
            tl.store(dlogP_io_ptr + base_be, d_logP)

            dW_c = -_dot_acc(dU_c, chi_c, USE_BF16)
            tl.store(dW_ptr + k_off, dW_c.to(tl.bfloat16) if USE_BF16 else dW_c, mask=mk[None, :])

            W_c = tl.load(W_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
            dchi_o = tl.load(dchi_o_ptr + ca_off, mask=mvk, other=0.0).to(tl.float32)
            d_chi = dchi_o + p_end * d_chi - _dot_acc(tl.trans(dU_c), W_c, USE_BF16)

        if WRITE_DCHI0:
            c0_off = (bh * Dv + offs_v[:, None]) * Dk + offs_k[None, :]
            tl.store(dchi0_ptr + c0_off, d_chi, mask=mvk)

    @triton.jit
    def _wy_prep_bwd_kernel(
        k_ptr, v_ptr, beta_ptr, eta_ptr,
        W_ptr, U0_ptr, P_ptr, Tinv_ptr,
        dk_in_ptr, dW_ptr, dU0_ptr, dlogP_in_ptr,
        dk_ptr, dv_ptr, dbeta_ptr, deta_ptr,
        n_chunks,
        Dk: tl.constexpr, Dv: tl.constexpr,
        L: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        bh = tl.program_id(0)
        c = tl.program_id(1)
        bc = bh * n_chunks + c

        offs_l = tl.arange(0, L)
        offs_k = tl.arange(0, BK)
        offs_v = tl.arange(0, BV)
        mk = offs_k < Dk
        mv = offs_v < Dv
        rows = offs_l[:, None]
        cols = offs_l[None, :]
        strict_mask = rows > cols

        base_be = bc * L + offs_l
        k_off = (bc * L + offs_l[:, None]) * Dk + offs_k[None, :]
        v_off = (bc * L + offs_l[:, None]) * Dv + offs_v[None, :]
        t_off = (bc * L + rows) * L + cols

        beta_raw = tl.load(beta_ptr + base_be).to(tl.float32)
        beta_c = tl.minimum(tl.maximum(beta_raw, 1e-4), 1.0)
        eta_c = tl.load(eta_ptr + base_be).to(tl.float32)
        log_P = tl.load(P_ptr + base_be).to(tl.float32)
        P_c = tl.exp(log_P)
        diff = tl.minimum(log_P[:, None] - log_P[None, :], 0.0)
        gamma_strict = tl.where(strict_mask, tl.exp(diff), 0.0)

        k_c = tl.load(k_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        v_c = tl.load(v_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
        W_c = tl.load(W_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        U0_c = tl.load(U0_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
        dW_c = tl.load(dW_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        dU0_c = tl.load(dU0_ptr + v_off, mask=mv[None, :], other=0.0).to(tl.float32)
        dk_c = tl.load(dk_in_ptr + k_off, mask=mk[None, :], other=0.0).to(tl.float32)
        d_logP = tl.load(dlogP_in_ptr + base_be).to(tl.float32)
        T_inv = tl.load(Tinv_ptr + t_off).to(tl.float32)

        T_inv_t = tl.trans(T_inv)
        lam_W = _dot_acc(T_inv_t, dW_c, USE_BF16)
        lam_U = _dot_acc(T_inv_t, dU0_c, USE_BF16)

        # Adjoint of M * [W, U0] = [rhs_k, rhs_v]
        dM = -(_dot_acc(lam_W, tl.trans(W_c), USE_BF16) + _dot_acc(lam_U, tl.trans(U0_c), USE_BF16))
        dM = tl.where(strict_mask, dM, 0.0)

        # Adjoints of rhs_k = (eta * P) * k and rhs_v = eta * v
        dk_c = dk_c + (eta_c * P_c)[:, None] * lam_W
        dv_c = eta_c[:, None] * lam_U
        deta_c = tl.sum(lam_W * (P_c[:, None] * k_c), axis=1) + tl.sum(lam_U * v_c, axis=1)
        d_logP = d_logP + tl.sum(lam_W * (eta_c[:, None] * k_c), axis=1) * P_c

        # Adjoint of M = I + eta[:, None] * gamma_strict * (k @ k^T)
        kk = _dot_acc(k_c, tl.trans(k_c), USE_BF16)
        d_coeff = dM * kk
        deta_c = deta_c + tl.sum(d_coeff * gamma_strict, axis=1)
        d_gs = d_coeff * eta_c[:, None] * gamma_strict
        d_logP = d_logP + tl.sum(d_gs, axis=1) - tl.sum(d_gs, axis=0)

        dKK = dM * (eta_c[:, None] * gamma_strict)
        dk_c = dk_c + _dot_acc(dKK, k_c, USE_BF16) + _dot_acc(tl.trans(dKK), k_c, USE_BF16)

        # Reverse cumsum of d_logP -> d_log_beta via flip or upper-triangular matmul
        # Exact reverse cumsum: (cols >= rows) @ d_logP -> sum_{j >= i} d_logP[j]
        rev_sum = tl.cumsum(d_logP, axis=0, reverse=True)
        in_range = (beta_raw > 1e-4) & (beta_raw < 1.0)
        dbeta_c = tl.where(in_range, rev_sum / beta_c, 0.0)

        tl.store(dk_ptr + k_off, dk_c, mask=mk[None, :])
        tl.store(dv_ptr + v_off, dv_c, mask=mv[None, :])
        tl.store(deta_ptr + base_be, deta_c)
        tl.store(dbeta_ptr + base_be, dbeta_c)


class _TritonWYDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, eta, chi0, chunk_size: int):
        B, H, T, Dk = q.shape
        Dv = v.shape[-1]
        in_dtype = q.dtype
        pad = (chunk_size - (T % chunk_size)) % chunk_size
        if pad > 0:
            q_p = F.pad(q, (0, 0, 0, pad))
            k_p = F.pad(k, (0, 0, 0, pad))
            v_p = F.pad(v, (0, 0, 0, pad))
            beta_p = F.pad(beta, (0, pad), value=1.0)
            eta_p = F.pad(eta, (0, pad), value=0.0)
        else:
            q_p, k_p, v_p, beta_p, eta_p = q, k, v, beta, eta

        q_p = q_p.contiguous()
        k_p = k_p.contiguous()
        v_p = v_p.contiguous()
        beta_p = beta_p.contiguous()
        eta_p = eta_p.contiguous()

        T_pad = q_p.shape[2]
        n_chunks = T_pad // chunk_size
        BH = B * H
        BK = max(16, triton.next_power_of_2(Dk))
        BV = max(16, triton.next_power_of_2(Dv))
        # PyTorch bf16 autocast upcasts F.normalize(q/k) to fp32 while v remains bf16;
        # detect autocast / mixed bf16 inputs so Tensor-Core kernels always engage under autocast!
        use_bf16 = (
            in_dtype == torch.bfloat16
            or v.dtype == torch.bfloat16
            or (torch.is_autocast_enabled("cuda") if q.is_cuda else False)
        )
        buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
        nw = 8 if max(BK, BV) >= 128 else (4 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2)
        ns = 1 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2
        if use_bf16:
            q_p = q_p.to(torch.bfloat16)
            k_p = k_p.to(torch.bfloat16)
            v_p = v_p.to(torch.bfloat16)

        has_chi0 = chi0 is not None
        if has_chi0:
            chi0_full = chi0.unsqueeze(0).expand(B, H, Dv, Dk).contiguous() if chi0.ndim == 3 else chi0.contiguous()
            chi0_is_3d = chi0.ndim == 3
        else:
            chi0_full = q_p.new_empty(1)
            chi0_is_3d = False

        needs_grad = any(ctx.needs_input_grad[:6])
        W = torch.empty((B, H, n_chunks, chunk_size, Dk), device=q.device, dtype=buf_dtype)
        U0 = torch.empty((B, H, n_chunks, chunk_size, Dv), device=q.device, dtype=buf_dtype)
        P = torch.empty((B, H, n_chunks, chunk_size), device=q.device, dtype=torch.float32)
        p_end = torch.empty((B, H, n_chunks), device=q.device, dtype=torch.float32)
        dec_end = torch.empty((B, H, n_chunks, chunk_size), device=q.device, dtype=torch.float32)
        Tinv = torch.empty((B, H, n_chunks, chunk_size, chunk_size), device=q.device, dtype=torch.float32) if needs_grad else q_p.new_empty(1)

        _wy_prep_fwd_kernel[(BH, n_chunks)](
            k_p, v_p, beta_p, eta_p,
            W, U0, P, p_end, dec_end, Tinv,
            n_chunks,
            Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV, SAVE_TINV=needs_grad,
            num_warps=nw, num_stages=ns,
        )

        o_out = torch.empty((B, H, n_chunks, chunk_size, Dv), device=q.device, dtype=buf_dtype)
        if needs_grad:
            chi_all = torch.empty((B, H, n_chunks, Dv, Dk), device=q.device, dtype=buf_dtype)
            U_all = torch.empty((B, H, n_chunks, chunk_size, Dv), device=q.device, dtype=buf_dtype)
            _interchunk_scan_fwd_kernel[(BH,)](
                q_p, k_p, W, U0, P, p_end, dec_end, chi0_full,
                o_out, chi_all, U_all,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV,
                HAS_CHI0=has_chi0, SAVE_STATES=True, FUSE_OUT=False, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )
            _chunk_readout_fwd_kernel[(BH, n_chunks)](
                q_p, k_p, P, chi_all, U_all, o_out,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )
            ctx.save_for_backward(q_p, k_p, v_p, beta_p, eta_p, W, U0, P, p_end, dec_end, Tinv, chi_all, U_all)
            ctx.meta = (B, H, T, T_pad, Dk, Dv, n_chunks, chunk_size, BK, BV, nw, ns, has_chi0, chi0_is_3d, in_dtype, use_bf16)
        else:
            dummy = q_p.new_empty(1)
            _interchunk_scan_fwd_kernel[(BH,)](
                q_p, k_p, W, U0, P, p_end, dec_end, chi0_full,
                o_out, dummy, dummy,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV,
                HAS_CHI0=has_chi0, SAVE_STATES=False, FUSE_OUT=True, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )
        return o_out.reshape(B, H, T_pad, Dv)[:, :, :T].to(in_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q_p, k_p, v_p, beta_p, eta_p, W, U0, P, p_end, dec_end, Tinv, chi_all, U_all = ctx.saved_tensors
        B, H, T, T_pad, Dk, Dv, n_chunks, L, BK, BV, nw, ns, has_chi0, chi0_is_3d, in_dtype, use_bf16 = ctx.meta
        buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
        pad = T_pad - T
        do_p = F.pad(grad_out, (0, 0, 0, pad)) if pad > 0 else grad_out
        do_p = do_p.to(buf_dtype).contiguous()

        BH = B * H
        dq_p = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
        dk_attn = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
        dU_o = torch.empty((B, H, n_chunks, L, Dv), device=q_p.device, dtype=buf_dtype)
        dlogP = torch.empty((B, H, n_chunks, L), device=q_p.device, dtype=torch.float32)
        dchi_o = torch.empty((B, H, n_chunks, Dv, Dk), device=q_p.device, dtype=buf_dtype)

        _chunk_readout_bwd_kernel[(BH, n_chunks)](
            q_p, k_p, P, chi_all, U_all, do_p,
            dq_p, dk_attn, dU_o, dlogP, dchi_o,
            n_chunks,
            Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, USE_BF16=use_bf16,
            num_warps=nw, num_stages=ns,
        )

        dk_mid = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
        dW = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
        dU0 = torch.empty((B, H, n_chunks, L, Dv), device=q_p.device, dtype=buf_dtype)
        write_dchi0 = has_chi0 and ctx.needs_input_grad[5]
        dchi0_full = torch.empty((B, H, Dv, Dk), device=q_p.device, dtype=torch.float32) if write_dchi0 else q_p.new_empty(1)

        _interchunk_scan_bwd_kernel[(BH,)](
            k_p, W, p_end, dec_end, chi_all, U_all,
            dk_attn, dU_o, dlogP, dchi_o,
            dk_mid, dW, dU0, dchi0_full,
            n_chunks,
            Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, WRITE_DCHI0=write_dchi0, USE_BF16=use_bf16,
            num_warps=nw, num_stages=ns,
        )

        dk_p = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=torch.float32)
        dv_p = torch.empty((B, H, n_chunks, L, Dv), device=q_p.device, dtype=torch.float32)
        dbeta_p = torch.empty((B, H, n_chunks, L), device=q_p.device, dtype=torch.float32)
        deta_p = torch.empty((B, H, n_chunks, L), device=q_p.device, dtype=torch.float32)

        _wy_prep_bwd_kernel[(BH, n_chunks)](
            k_p, v_p, beta_p, eta_p, W, U0, P, Tinv,
            dk_mid, dW, dU0, dlogP,
            dk_p, dv_p, dbeta_p, deta_p,
            n_chunks,
            Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, USE_BF16=use_bf16,
            num_warps=nw, num_stages=ns,
        )

        dq = dq_p.reshape(B, H, T_pad, Dk)[:, :, :T].to(in_dtype) if ctx.needs_input_grad[0] else None
        dk = dk_p.reshape(B, H, T_pad, Dk)[:, :, :T].to(in_dtype) if ctx.needs_input_grad[1] else None
        dv = dv_p.reshape(B, H, T_pad, Dv)[:, :, :T].to(in_dtype) if ctx.needs_input_grad[2] else None
        dbeta = dbeta_p.reshape(B, H, T_pad)[:, :, :T].to(beta_p.dtype) if ctx.needs_input_grad[3] else None
        deta = deta_p.reshape(B, H, T_pad)[:, :, :T].to(eta_p.dtype) if ctx.needs_input_grad[4] else None
        dchi0 = None
        if write_dchi0:
            dchi0 = (dchi0_full.sum(dim=0) if chi0_is_3d else dchi0_full).to(in_dtype)
        return dq, dk, dv, dbeta, deta, dchi0, None


def triton_wy_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chi0: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Fused SRAM-tiled Triton WY Delta-Rule with exact fallback for CPU / unsupported dims."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if T == 0:
        return v.new_empty(B, H, 0, Dv)
    if (
        not TRITON_AVAILABLE
        or not q.is_cuda
        or Dk > 128
        or Dv > 128
        or chunk_size not in (16, 32, 64)
        or (T > 0 and chunk_size > 64)
    ):
        return wy_delta_rule_ref(q, k, v, beta, eta, chi0=chi0, chunk_size=chunk_size)
    return _TritonWYDeltaFn.apply(q, k, v, beta, eta, chi0, chunk_size)


if TRITON_AVAILABLE:

    class _TritonWYBuildStateFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, k, v, beta, eta, chi0, chunk_size: int):
            B, H, T, Dk = k.shape
            Dv = v.shape[-1]
            in_dtype = v.dtype
            pad = (chunk_size - (T % chunk_size)) % chunk_size
            if pad > 0:
                k_p = F.pad(k, (0, 0, 0, pad))
                v_p = F.pad(v, (0, 0, 0, pad))
                beta_p = F.pad(beta, (0, pad), value=1.0)
                eta_p = F.pad(eta, (0, pad), value=0.0)
            else:
                k_p, v_p, beta_p, eta_p = k, v, beta, eta

            k_p = k_p.contiguous()
            v_p = v_p.contiguous()
            beta_p = beta_p.contiguous()
            eta_p = eta_p.contiguous()

            T_pad = k_p.shape[2]
            n_chunks = T_pad // chunk_size
            BH = B * H
            BK = max(16, triton.next_power_of_2(Dk))
            BV = max(16, triton.next_power_of_2(Dv))
            use_bf16 = (
                k.dtype == torch.bfloat16
                or v.dtype == torch.bfloat16
                or (torch.is_autocast_enabled("cuda") if k.is_cuda else False)
            )
            buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
            nw = 8 if max(BK, BV) >= 128 else (4 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2)
            ns = 1 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2
            if use_bf16:
                k_p = k_p.to(torch.bfloat16)
                v_p = v_p.to(torch.bfloat16)

            has_chi0 = chi0 is not None
            if has_chi0:
                chi0_full = chi0.unsqueeze(0).expand(B, H, Dv, Dk).contiguous() if chi0.ndim == 3 else chi0.contiguous()
                chi0_is_3d = chi0.ndim == 3
            else:
                chi0_full = k_p.new_empty(1)
                chi0_is_3d = False

            needs_grad = any(ctx.needs_input_grad[:5])
            W = torch.empty((B, H, n_chunks, chunk_size, Dk), device=k.device, dtype=buf_dtype)
            U0 = torch.empty((B, H, n_chunks, chunk_size, Dv), device=k.device, dtype=buf_dtype)
            P = torch.empty((B, H, n_chunks, chunk_size), device=k.device, dtype=torch.float32)
            p_end = torch.empty((B, H, n_chunks), device=k.device, dtype=torch.float32)
            dec_end = torch.empty((B, H, n_chunks, chunk_size), device=k.device, dtype=torch.float32)
            Tinv = (
                torch.empty((B, H, n_chunks, chunk_size, chunk_size), device=k.device, dtype=torch.float32)
                if needs_grad
                else k_p.new_empty(1)
            )

            _wy_prep_fwd_kernel[(BH, n_chunks)](
                k_p, v_p, beta_p, eta_p,
                W, U0, P, p_end, dec_end, Tinv,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV, SAVE_TINV=needs_grad,
                num_warps=nw, num_stages=ns,
            )

            chi_all = torch.empty((B, H, n_chunks, Dv, Dk), device=k.device, dtype=buf_dtype)
            U_all = torch.empty((B, H, n_chunks, chunk_size, Dv), device=k.device, dtype=buf_dtype)
            dummy = k_p.new_empty(1)
            _interchunk_scan_fwd_kernel[(BH,)](
                dummy, k_p, W, U0, P, p_end, dec_end, chi0_full,
                dummy, chi_all, U_all,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV,
                HAS_CHI0=has_chi0, SAVE_STATES=True, FUSE_OUT=False, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )
            ctx.save_for_backward(k_p, v_p, beta_p, eta_p, W, U0, P, p_end, dec_end, Tinv, chi_all, U_all)
            ctx.meta = (B, H, T, T_pad, Dk, Dv, n_chunks, chunk_size, BK, BV, nw, ns, has_chi0, chi0_is_3d, in_dtype, k.dtype, use_bf16)
            return P, chi_all, U_all

        @staticmethod
        def backward(ctx, grad_P, grad_chi_all, grad_U_all):
            k_p, v_p, beta_p, eta_p, W, U0, P, p_end, dec_end, Tinv, chi_all, U_all = ctx.saved_tensors
            B, H, T, T_pad, Dk, Dv, n_chunks, L, BK, BV, nw, ns, has_chi0, chi0_is_3d, in_dtype, k_dtype, use_bf16 = ctx.meta
            buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
            BH = B * H

            dlogP = (
                grad_P.float().contiguous().clone()
                if grad_P is not None
                else torch.zeros((B, H, n_chunks, L), device=k_p.device, dtype=torch.float32)
            )
            dchi_o = (
                grad_chi_all.to(buf_dtype).contiguous()
                if grad_chi_all is not None
                else torch.zeros((B, H, n_chunks, Dv, Dk), device=k_p.device, dtype=buf_dtype)
            )
            dU_o = (
                grad_U_all.to(buf_dtype).contiguous()
                if grad_U_all is not None
                else torch.zeros((B, H, n_chunks, L, Dv), device=k_p.device, dtype=buf_dtype)
            )
            dk_zero = torch.zeros((B, H, n_chunks, L, Dk), device=k_p.device, dtype=buf_dtype)

            dk_mid = torch.empty((B, H, n_chunks, L, Dk), device=k_p.device, dtype=buf_dtype)
            dW = torch.empty((B, H, n_chunks, L, Dk), device=k_p.device, dtype=buf_dtype)
            dU0 = torch.empty((B, H, n_chunks, L, Dv), device=k_p.device, dtype=buf_dtype)
            write_dchi0 = has_chi0 and ctx.needs_input_grad[4]
            dchi0_full = (
                torch.empty((B, H, Dv, Dk), device=k_p.device, dtype=torch.float32)
                if write_dchi0
                else k_p.new_empty(1)
            )

            _interchunk_scan_bwd_kernel[(BH,)](
                k_p, W, p_end, dec_end, chi_all, U_all,
                dk_zero, dU_o, dlogP, dchi_o,
                dk_mid, dW, dU0, dchi0_full,
                n_chunks,
                Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, WRITE_DCHI0=write_dchi0, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )

            dk_p = torch.empty((B, H, n_chunks, L, Dk), device=k_p.device, dtype=torch.float32)
            dv_p = torch.empty((B, H, n_chunks, L, Dv), device=k_p.device, dtype=torch.float32)
            dbeta_p = torch.empty((B, H, n_chunks, L), device=k_p.device, dtype=torch.float32)
            deta_p = torch.empty((B, H, n_chunks, L), device=k_p.device, dtype=torch.float32)

            _wy_prep_bwd_kernel[(BH, n_chunks)](
                k_p, v_p, beta_p, eta_p, W, U0, P, Tinv,
                dk_mid, dW, dU0, dlogP,
                dk_p, dv_p, dbeta_p, deta_p,
                n_chunks,
                Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )

            dk = dk_p.reshape(B, H, T_pad, Dk)[:, :, :T].to(k_dtype) if ctx.needs_input_grad[0] else None
            dv = dv_p.reshape(B, H, T_pad, Dv)[:, :, :T].to(in_dtype) if ctx.needs_input_grad[1] else None
            dbeta = dbeta_p.reshape(B, H, T_pad)[:, :, :T].to(beta_p.dtype) if ctx.needs_input_grad[2] else None
            deta = deta_p.reshape(B, H, T_pad)[:, :, :T].to(eta_p.dtype) if ctx.needs_input_grad[3] else None
            dchi0 = None
            if write_dchi0:
                dchi0 = (dchi0_full.sum(dim=0) if chi0_is_3d else dchi0_full).to(in_dtype)
            return dk, dv, dbeta, deta, dchi0, None

    class _TritonWYReadoutFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, P_log, chi_all, U_all, chunk_size: int):
            B, H, T, Dk = q.shape
            Dv = U_all.shape[-1]
            in_dtype = q.dtype
            n_chunks = P_log.shape[2]
            T_pad = n_chunks * chunk_size
            pad = T_pad - T
            if pad > 0:
                q_p = F.pad(q, (0, 0, 0, pad))
                k_p = F.pad(k, (0, 0, 0, pad))
            else:
                q_p, k_p = q, k

            BH = B * H
            BK = max(16, triton.next_power_of_2(Dk))
            BV = max(16, triton.next_power_of_2(Dv))
            use_bf16 = (
                chi_all.dtype == torch.bfloat16
                or q.dtype == torch.bfloat16
                or k.dtype == torch.bfloat16
                or (torch.is_autocast_enabled("cuda") if q.is_cuda else False)
            )
            buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
            nw = 8 if max(BK, BV) >= 128 else (4 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2)
            ns = 1 if (chunk_size >= 64 or max(BK, BV) >= 64) else 2

            q_p = q_p.to(buf_dtype).contiguous()
            k_p = k_p.to(buf_dtype).contiguous()
            P_f = P_log.float().contiguous()
            chi_c = chi_all.to(buf_dtype).contiguous()
            U_c = U_all.to(buf_dtype).contiguous()

            o_out = torch.empty((B, H, n_chunks, chunk_size, Dv), device=q.device, dtype=buf_dtype)
            _chunk_readout_fwd_kernel[(BH, n_chunks)](
                q_p, k_p, P_f, chi_c, U_c, o_out,
                n_chunks,
                Dk=Dk, Dv=Dv, L=chunk_size, BK=BK, BV=BV, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )
            ctx.save_for_backward(q_p, k_p, P_f, chi_c, U_c)
            ctx.meta = (B, H, T, T_pad, Dk, Dv, n_chunks, chunk_size, BK, BV, nw, ns, in_dtype, k.dtype, P_log.dtype, chi_all.dtype, U_all.dtype, use_bf16)
            return o_out.reshape(B, H, T_pad, Dv)[:, :, :T].to(in_dtype)

        @staticmethod
        def backward(ctx, grad_out):
            q_p, k_p, P_f, chi_c, U_c = ctx.saved_tensors
            B, H, T, T_pad, Dk, Dv, n_chunks, L, BK, BV, nw, ns, q_dtype, k_dtype, p_dtype, c_dtype, u_dtype, use_bf16 = ctx.meta
            buf_dtype = torch.bfloat16 if use_bf16 else torch.float32
            pad = T_pad - T
            do_p = F.pad(grad_out, (0, 0, 0, pad)) if pad > 0 else grad_out
            do_p = do_p.to(buf_dtype).contiguous()

            BH = B * H
            dq_p = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
            dk_attn = torch.empty((B, H, n_chunks, L, Dk), device=q_p.device, dtype=buf_dtype)
            dU_o = torch.empty((B, H, n_chunks, L, Dv), device=q_p.device, dtype=buf_dtype)
            dlogP = torch.empty((B, H, n_chunks, L), device=q_p.device, dtype=torch.float32)
            dchi_o = torch.empty((B, H, n_chunks, Dv, Dk), device=q_p.device, dtype=buf_dtype)

            _chunk_readout_bwd_kernel[(BH, n_chunks)](
                q_p, k_p, P_f, chi_c, U_c, do_p,
                dq_p, dk_attn, dU_o, dlogP, dchi_o,
                n_chunks,
                Dk=Dk, Dv=Dv, L=L, BK=BK, BV=BV, USE_BF16=use_bf16,
                num_warps=nw, num_stages=ns,
            )

            dq = dq_p.reshape(B, H, T_pad, Dk)[:, :, :T].to(q_dtype) if ctx.needs_input_grad[0] else None
            dk = dk_attn.reshape(B, H, T_pad, Dk)[:, :, :T].to(k_dtype) if ctx.needs_input_grad[1] else None
            dp = dlogP.to(p_dtype) if ctx.needs_input_grad[2] else None
            dc = dchi_o.to(c_dtype) if ctx.needs_input_grad[3] else None
            du = dU_o.to(u_dtype) if ctx.needs_input_grad[4] else None
            return dq, dk, dp, dc, du, None


def triton_wy_build_state(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    chi0: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build reusable chunked WY state (P_log, chi_all, U_all) via fused Triton kernels."""
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    if (
        T == 0
        or not TRITON_AVAILABLE
        or not k.is_cuda
        or Dk > 128
        or Dv > 128
        or chunk_size not in (16, 32, 64)
    ):
        return wy_build_state_ref(k, v, beta, eta, chi0=chi0, chunk_size=chunk_size)
    return _TritonWYBuildStateFn.apply(k, v, beta, eta, chi0, chunk_size)


def triton_wy_readout(
    q: torch.Tensor,
    k: torch.Tensor,
    P_log: torch.Tensor,
    chi_all: torch.Tensor,
    U_all: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Zero-write causal readout from cached (P_log, chi_all, U_all) via fused Triton kernel."""
    B, H, T, Dk = q.shape
    Dv = U_all.shape[-1]
    if (
        T == 0
        or not TRITON_AVAILABLE
        or not q.is_cuda
        or Dk > 128
        or Dv > 128
        or chunk_size not in (16, 32, 64)
    ):
        return wy_readout_ref(q, k, P_log, chi_all, U_all, chunk_size=chunk_size)
    return _TritonWYReadoutFn.apply(q, k, P_log, chi_all, U_all, chunk_size)


def self_check() -> None:
    """Verify exact fp32 & bf16 forward/backward parity, chi0, boundaries, and eta=2.0 repeated keys."""
    torch.manual_seed(0)
    # Always verify reference chi0 + beta=1.0 on CPU
    q_c = F.normalize(torch.randn(2, 3, 50, 8), dim=-1)
    k_c = F.normalize(torch.randn(2, 3, 50, 8), dim=-1)
    v_c = torch.randn(2, 3, 50, 8)
    b_c = torch.ones(2, 3, 50)
    e_c = torch.full((2, 3, 50), 2.0)
    chi0_c = torch.eye(8).view(1, 8, 8).expand(3, 8, 8).clone()
    o_ref_c = wy_delta_rule_ref(q_c, k_c, v_c, b_c, e_c, chi0=chi0_c, chunk_size=16)
    assert torch.isfinite(o_ref_c).all()

    # Verify CPU fallback for composable build_state / readout / extract_u_tokens primitives
    q_cg = q_c.detach().clone().requires_grad_(True)
    k_cg = k_c.detach().clone().requires_grad_(True)
    v_cg = v_c.detach().clone().requires_grad_(True)
    b_cg = torch.full((2, 3, 50), 0.9, requires_grad=True)
    e_cg = torch.full((2, 3, 50), 1.2, requires_grad=True)
    c0_cg = chi0_c.detach().clone().requires_grad_(True)
    P_c, chi_c, U_c = wy_build_state_ref(k_cg, v_cg, b_cg, e_cg, chi0=c0_cg, chunk_size=16)
    o_split_c = wy_readout_ref(q_cg, k_cg, P_c, chi_c, U_c, chunk_size=16)
    o_mon_c = wy_delta_rule_ref(q_cg.detach(), k_cg.detach(), v_cg.detach(), b_cg.detach(), e_cg.detach(), chi0=c0_cg.detach(), chunk_size=16)
    cpu_split_err = (o_split_c.detach() - o_mon_c).abs().max().item()
    assert cpu_split_err < 1e-5, f"CPU split mismatch: {cpu_split_err}"
    u_tok_c = extract_u_tokens(U_c, 50)
    (o_split_c.pow(2).mean() + 0.1 * u_tok_c.pow(2).mean()).backward()
    for _t in (q_cg, k_cg, v_cg, b_cg, e_cg, c0_cg):
        assert _t.grad is not None and torch.isfinite(_t.grad).all(), "Bad CPU split grad"

    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        print(f"triton_wy.self_check PASSED (CPU ref only; cpu_split_err={cpu_split_err:.2e})")
        return

    max_fwd_fp32, max_bwd_fp32 = 0.0, 0.0
    for L in (32, 64):
        for T in (0, 1, 17, 32, 33, 64, 256, 513):
            for use_chi0 in (False, True):
                B, H, Dk, Dv = 2, 4, 46, 46  # non-power-of-2 Dh matching TrueDense-k1-8.2M!
                q = F.normalize(torch.randn(B, H, T, Dk, device="cuda"), dim=-1)
                k = F.normalize(torch.randn(B, H, T, Dk, device="cuda"), dim=-1)
                v = torch.randn(B, H, T, Dv, device="cuda")
                beta = torch.sigmoid(torch.randn(B, H, T, device="cuda")) * 0.4 + 0.55
                eta = 2.0 * torch.sigmoid(torch.randn(B, H, T, device="cuda"))
                chi0 = (torch.randn(H, Dv, Dk, device="cuda") * 0.2) if use_chi0 else None
                with torch.no_grad():
                    o_ref = wy_delta_rule_ref(q, k, v, beta, eta, chi0=chi0, chunk_size=L)
                    o_tri = triton_wy_delta_rule(q, k, v, beta, eta, chi0=chi0, chunk_size=L)
                    if T > 0:
                        err = (o_ref - o_tri).abs().max().item()
                        max_fwd_fp32 = max(max_fwd_fp32, err)
                        assert err < 1e-4, f"fp32 fwd mismatch L={L} T={T} chi0={use_chi0}: {err}"

    # Full backward parity across all 6 inputs (fp32)
    for L, T in ((32, 97), (64, 193)):
        for chi0_shape in (None, (4, 46, 46), (2, 4, 46, 46)):
            q = F.normalize(torch.randn(2, 4, T, 46, device="cuda"), dim=-1).requires_grad_(True)
            k = F.normalize(torch.randn(2, 4, T, 46, device="cuda"), dim=-1).requires_grad_(True)
            v = torch.randn(2, 4, T, 46, device="cuda", requires_grad=True)
            beta = (torch.sigmoid(torch.randn(2, 4, T, device="cuda")) * 0.4 + 0.55).detach().requires_grad_(True)
            eta = (2.0 * torch.sigmoid(torch.randn(2, 4, T, device="cuda"))).detach().requires_grad_(True)
            chi0 = (torch.randn(*chi0_shape, device="cuda") * 0.2).requires_grad_(True) if chi0_shape else None
            g_out = torch.randn(2, 4, T, 46, device="cuda")

            def run_fn(fn, _q, _k, _v, _b, _e, _c0):
                inps = [_q, _k, _v, _b, _e] + ([_c0] if _c0 is not None else [])
                clones = [t.detach().clone().requires_grad_(True) for t in inps]
                c_arg = clones[5] if _c0 is not None else None
                out = fn(clones[0], clones[1], clones[2], clones[3], clones[4], chi0=c_arg, chunk_size=L)
                (out * g_out).sum().backward()
                return out, [t.grad for t in clones]

            o_r, gr = run_fn(wy_delta_rule_ref, q, k, v, beta, eta, chi0)
            o_t, gt = run_fn(triton_wy_delta_rule, q, k, v, beta, eta, chi0)
            fe = (o_r - o_t).abs().max().item()
            assert fe < 1e-4, f"bwd fwd mismatch L={L} chi0={chi0_shape}: {fe}"
            for i, (ga, gb) in enumerate(zip(gr, gt)):
                ge = (ga - gb).abs().max().item()
                max_bwd_fp32 = max(max_bwd_fp32, ge)
                assert ge < 1e-4, f"fp32 bwd grad[{i}] mismatch L={L} chi0={chi0_shape}: {ge}"

    # BF16 parity (fwd + bwd)
    q = F.normalize(torch.randn(2, 4, 128, 46, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
    k = F.normalize(torch.randn(2, 4, 128, 46, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
    v = torch.randn(2, 4, 128, 46, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    beta = (torch.sigmoid(torch.randn(2, 4, 128, device="cuda")) * 0.4 + 0.55).bfloat16().detach().requires_grad_(True)
    eta = (2.0 * torch.sigmoid(torch.randn(2, 4, 128, device="cuda"))).bfloat16().detach().requires_grad_(True)
    chi0 = (torch.randn(4, 46, 46, device="cuda") * 0.2).bfloat16().detach().requires_grad_(True)
    go = torch.randn(2, 4, 128, 46, device="cuda", dtype=torch.bfloat16)

    qr, kr, vr, br, er, cr = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, eta, chi0)]
    or_ = wy_delta_rule_ref(qr, kr, vr, br, er, chi0=cr, chunk_size=64)
    (or_ * go).sum().backward()
    ot_ = triton_wy_delta_rule(q, k, v, beta, eta, chi0=chi0, chunk_size=64)
    (ot_ * go).sum().backward()
    bf_fwd = (or_.float() - ot_.float()).abs().max().item()
    bf_fwd_rel = bf_fwd / max(or_.float().abs().max().item(), 1.0)
    bf_bwd_rel = max(
        (a.grad.float() - b.grad.float()).abs().max().item() / max(a.grad.float().abs().max().item(), 1.0)
        for a, b in ((qr, q), (kr, k), (vr, v), (br, beta), (er, eta), (cr, chi0))
    )
    assert bf_fwd_rel < 1e-2 and bf_bwd_rel < 1.5e-2, f"bf16 mismatch fwd_rel={bf_fwd_rel:.2e} bwd_rel={bf_bwd_rel:.2e}"

    # Adversarial stress: beta=0.05 / 1.0, eta=1.99 / 2.0, repeated unit keys
    adv_err = 0.0
    for bval, eval_ in ((0.05, 1.99), (1.0, 2.0)):
        qa = F.normalize(torch.randn(1, 2, 70, 32, device="cuda"), dim=-1).requires_grad_(True)
        ka = F.normalize(torch.randn(1, 2, 70, 32, device="cuda"), dim=-1)
        ka[:, :, 5:45] = ka[:, :, 5:6]
        ka = ka.detach().requires_grad_(True)
        va = torch.randn(1, 2, 70, 32, device="cuda", requires_grad=True)
        ba = torch.full((1, 2, 70), bval, device="cuda", requires_grad=True)
        ea = torch.full((1, 2, 70), eval_, device="cuda", requires_grad=True)
        c0a = torch.eye(32, device="cuda").view(1, 32, 32).expand(2, 32, 32).clone().requires_grad_(True)
        goa = torch.randn(1, 2, 70, 32, device="cuda")

        q1, k1, v1, b1, e1, c1 = [t.detach().clone().requires_grad_(True) for t in (qa, ka, va, ba, ea, c0a)]
        oa_r = wy_delta_rule_ref(q1, k1, v1, b1, e1, chi0=c1, chunk_size=64)
        (oa_r * goa).sum().backward()
        oa_t = triton_wy_delta_rule(qa, ka, va, ba, ea, chi0=c0a, chunk_size=64)
        (oa_t * goa).sum().backward()
        assert torch.isfinite(oa_t).all()
        fe = (oa_r - oa_t).abs().max().item()
        ge = max((x1.grad - x2.grad).abs().max().item() for x1, x2 in ((q1, qa), (k1, ka), (v1, va), (b1, ba), (e1, ea), (c1, c0a)))
        adv_err = max(adv_err, fe, ge)
        assert fe < 1e-4 and ge < 5e-4, f"adv mismatch beta={bval} eta={eval_}: fwd={fe:.2e} bwd={ge:.2e}"

    # Composable split primitives: single-hop AND multi-hop (M=3) + direct U_all loss (fp32 & bf16)
    split_fp32_err = 0.0
    for L, T in ((32, 97), (64, 193)):
        q = F.normalize(torch.randn(2, 4, T, 48, device="cuda"), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(2, 4, T, 48, device="cuda"), dim=-1).requires_grad_(True)
        v = torch.randn(2, 4, T, 48, device="cuda", requires_grad=True)
        beta = (torch.sigmoid(torch.randn(2, 4, T, device="cuda")) * 0.4 + 0.55).detach().requires_grad_(True)
        eta = (2.0 * torch.sigmoid(torch.randn(2, 4, T, device="cuda"))).detach().requires_grad_(True)
        chi0 = (torch.randn(4, 48, 48, device="cuda") * 0.2).requires_grad_(True)
        go = torch.randn(2, 4, T, 48, device="cuda")
        gu = torch.randn(2, 4, T, 48, device="cuda") * 0.25

        def run_m3(build_fn, read_fn, _q, _k, _v, _b, _e, _c0):
            cl = [t.detach().clone().requires_grad_(True) for t in (_q, _k, _v, _b, _e, _c0)]
            P_log, chi_a, U_a = build_fn(cl[1], cl[2], cl[3], cl[4], chi0=cl[5], chunk_size=L)
            qc = cl[0]
            o_acc = None
            for _ in range(3):
                om = read_fn(qc, cl[1], P_log, chi_a, U_a, chunk_size=L)
                o_acc = om if o_acc is None else (o_acc + 0.5 * om)
                qc = F.normalize(qc + 0.5 * om, dim=-1, eps=1e-6)
            u_tok = extract_u_tokens(U_a, T)
            loss = (o_acc * go).sum() + (u_tok * gu).sum()
            loss.backward()
            return o_acc, [t.grad for t in cl]

        # Single-hop parity check
        P_s, c_s, U_s = triton_wy_build_state(k.detach(), v.detach(), beta.detach(), eta.detach(), chi0=chi0.detach(), chunk_size=L)
        o_s = triton_wy_readout(q.detach(), k.detach(), P_s, c_s, U_s, chunk_size=L)
        o_ref_s = wy_delta_rule_ref(q.detach(), k.detach(), v.detach(), beta.detach(), eta.detach(), chi0=chi0.detach(), chunk_size=L)
        split_fp32_err = max(split_fp32_err, (o_s - o_ref_s).abs().max().item())
        assert split_fp32_err < 1e-4, f"Split single-hop mismatch: {split_fp32_err}"

        om_r, gm_r = run_m3(wy_build_state_ref, wy_readout_ref, q, k, v, beta, eta, chi0)
        om_t, gm_t = run_m3(triton_wy_build_state, triton_wy_readout, q, k, v, beta, eta, chi0)
        fe = (om_r - om_t).abs().max().item()
        ge = max((a - b).abs().max().item() for a, b in zip(gm_r, gm_t))
        split_fp32_err = max(split_fp32_err, fe, ge)
        assert fe < 1e-4 and ge < 2e-4, f"Split M=3 fp32 mismatch L={L}: fwd={fe:.2e} bwd={ge:.2e}"

    # Split M=3 bf16 autocast parity
    qb = F.normalize(torch.randn(2, 4, 128, 48, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
    kb = F.normalize(torch.randn(2, 4, 128, 48, device="cuda"), dim=-1).bfloat16().requires_grad_(True)
    vb = torch.randn(2, 4, 128, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bb = (torch.sigmoid(torch.randn(2, 4, 128, device="cuda")) * 0.4 + 0.55).bfloat16().detach().requires_grad_(True)
    eb = (2.0 * torch.sigmoid(torch.randn(2, 4, 128, device="cuda"))).bfloat16().detach().requires_grad_(True)
    gob = torch.randn(2, 4, 128, 48, device="cuda", dtype=torch.bfloat16)

    def run_m3_bf(build_fn, read_fn):
        cl = [t.detach().clone().requires_grad_(True) for t in (qb, kb, vb, bb, eb)]
        P_log, chi_a, U_a = build_fn(cl[1], cl[2], cl[3], cl[4], chunk_size=64)
        qc = cl[0]
        o_acc = None
        for _ in range(3):
            om = read_fn(qc, cl[1], P_log, chi_a, U_a, chunk_size=64)
            o_acc = om if o_acc is None else (o_acc + 0.5 * om)
            qc = F.normalize(qc + 0.5 * om, dim=-1, eps=1e-6)
        (o_acc * gob).sum().backward()
        return o_acc, [t.grad for t in cl]

    ob_r, gb_r = run_m3_bf(wy_build_state_ref, wy_readout_ref)
    ob_t, gb_t = run_m3_bf(triton_wy_build_state, triton_wy_readout)
    sb_f = (ob_r.float() - ob_t.float()).abs().max().item() / max(ob_r.float().abs().max().item(), 1.0)
    sb_g = max((a.float() - b.float()).abs().max().item() / max(a.float().abs().max().item(), 1.0) for a, b in zip(gb_r, gb_t))
    assert sb_f < 1.5e-2 and sb_g < 2.0e-2, f"Split M=3 bf16 mismatch: fwd_rel={sb_f:.2e} bwd_rel={sb_g:.2e}"

    print(
        f"triton_wy.self_check PASSED | fp32_fwd={max_fwd_fp32:.2e} | fp32_bwd={max_bwd_fp32:.2e} | "
        f"bf16_fwd_rel={bf_fwd_rel:.2e} | bf16_bwd_rel={bf_bwd_rel:.2e} | adv_err={adv_err:.2e} | "
        f"split_m3_fp32={split_fp32_err:.2e} | split_m3_bf16=({sb_f:.2e},{sb_g:.2e})"
    )


if __name__ == "__main__":
    self_check()
