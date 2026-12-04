"""Triton kernels for Inkling 2's attention residuals and Inkling-2-Mini's message gates, CUDA only. The residuals
normalize each stream, score the queries, softmax over streams and combine in fp32 without materializing the stacked
``fp32`` stream tensor; the message gate fuses its dual RMS norm and its ``tanh`` residual mix."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.hyper_connection import require_shape

_NORM_BLOCK = 1024
_COMBINE_COLS = 128
_DQUERY_TOKENS = 64
_ELEM_BLOCK = 1024


def _norm_block(hidden: int) -> int:
    return min(_NORM_BLOCK, max(16, triton.next_power_of_2(hidden)))


def _combine_block(hidden: int) -> int:
    return min(_COMBINE_COLS, max(16, triton.next_power_of_2(hidden)))


def _pad_lanes(count: int) -> int:
    """At least two lanes, so reductions over streams or queries never collapse a size-1 axis."""
    return max(2, triton.next_power_of_2(count))


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_stats_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    logits_ptr,
    n_tokens,
    hidden,
    norm_eps,
    inv_sqrt_h,
    B_FIN: tl.constexpr,
    S: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    q_lane = tl.arange(0, Q_PAD)
    in_q = q_lane < Q
    squares = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        if B_FIN == 0:
            x = tl.load(partial_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        else:
            is_block = s < B_FIN
            safe_s = tl.minimum(s, B_FIN - 1).to(tl.int64)
            xb = tl.load(block_ptr + (token * B_FIN + safe_s) * hidden + cols, mask=in_col & is_block, other=0.0).to(
                tl.float32
            )
            xp = tl.load(partial_ptr + token * hidden + cols, mask=in_col & (~is_block), other=0.0).to(tl.float32)
            x = tl.where(is_block, xb, xp)
        q_tile = tl.load(
            query_ptr + q_lane[:, None] * hidden + cols[None, :],
            mask=in_q[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        squares += x * x
        dots += q_tile * x[None, :]
    inv_rms = tl.rsqrt(tl.sum(squares, axis=0) / hidden + norm_eps)
    logits = tl.sum(dots, axis=1) * (inv_rms * inv_sqrt_h)
    stream_idx = token * S + s
    tl.store(inv_rms_ptr + stream_idx, inv_rms)
    tl.store(logits_ptr + stream_idx * Q + q_lane, logits, mask=in_q)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_combine_fwd_kernel(
    block_ptr,
    partial_ptr,
    inv_rms_ptr,
    logits_ptr,
    weights_ptr,
    out_ptr,
    n_tokens,
    hidden,
    B_FIN: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SAVE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    in_col = cols < hidden
    s_lane = tl.arange(0, S_PAD)
    q_lane = tl.arange(0, Q_PAD)
    in_s = s_lane < S
    in_q = q_lane < Q
    in_sq = in_s[:, None] & in_q[None, :]
    sq_offsets = (token * S + s_lane[:, None]) * Q + q_lane[None, :]
    raw_logits = tl.load(logits_ptr + sq_offsets, mask=in_sq, other=0.0)
    # Keep padded q >= Q columns finite (0.0 across valid s), so max and sum_exp never produce 0 / 0 NaNs.
    logits = tl.where(in_s[:, None], raw_logits, -float("inf"))
    max_logits = tl.max(logits, axis=0)
    exps = tl.where(in_sq, tl.exp(logits - max_logits[None, :]), 0.0)
    denom = tl.where(in_q, tl.sum(exps, axis=0), 1.0)
    weights = tl.where(in_sq, exps / denom[None, :], 0.0)
    if SAVE and col_block == 0:
        tl.store(weights_ptr + sq_offsets, weights, mask=in_sq)
    inv_rms = tl.load(inv_rms_ptr + token * S + s_lane, mask=in_s, other=0.0)
    scaled = weights * inv_rms[:, None]
    partial_row = tl.load(partial_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    if B_FIN == 0:
        w_partial = tl.sum(scaled, axis=0)
        out_tile = w_partial[:, None] * partial_row[None, :]
    else:
        in_b = s_lane < B_FIN
        safe_b = tl.minimum(s_lane, B_FIN - 1).to(tl.int64)
        block_tile = tl.load(
            block_ptr + (token * B_FIN + safe_b[:, None]) * hidden + cols[None, :],
            mask=in_b[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        streams = block_tile + tl.where(s_lane[:, None] == B_FIN, 1.0, 0.0) * partial_row[None, :]
        out_tile = tl.sum(scaled[:, :, None] * streams[:, None, :], axis=0)
    tl.store(
        out_ptr + (token * Q + q_lane[:, None]) * hidden + cols[None, :],
        out_tile,
        mask=in_q[:, None] & in_col[None, :],
    )


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_grad_u_bwd_kernel(
    grad_out_ptr,
    block_ptr,
    partial_ptr,
    inv_rms_ptr,
    u_ptr,
    n_tokens,
    hidden,
    B_FIN: tl.constexpr,
    S: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    q_lane = tl.arange(0, Q_PAD)
    in_q = q_lane < Q
    dots = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        if B_FIN == 0:
            x = tl.load(partial_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        else:
            is_block = s < B_FIN
            safe_s = tl.minimum(s, B_FIN - 1).to(tl.int64)
            xb = tl.load(block_ptr + (token * B_FIN + safe_s) * hidden + cols, mask=in_col & is_block, other=0.0).to(
                tl.float32
            )
            xp = tl.load(partial_ptr + token * hidden + cols, mask=in_col & (~is_block), other=0.0).to(tl.float32)
            x = tl.where(is_block, xb, xp)
        g_tile = tl.load(
            grad_out_ptr + (token * Q + q_lane[:, None]) * hidden + cols[None, :],
            mask=in_q[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        dots += g_tile * x[None, :]
    stream_idx = token * S + s
    inv_rms = tl.load(inv_rms_ptr + stream_idx)
    tl.store(u_ptr + stream_idx * Q + q_lane, tl.sum(dots, axis=1) * inv_rms, mask=in_q)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_dx_bwd_kernel(
    grad_out_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    logits_ptr,
    weights_ptr,
    u_ptr,
    dl_r_ptr,
    dblock_ptr,
    dpartial_ptr,
    n_tokens,
    hidden,
    inv_sqrt_h,
    B_FIN: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    WRITE_PARTIAL: tl.constexpr,
    STORE_DL: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    s_lane = tl.arange(0, S_PAD)
    q_lane = tl.arange(0, Q_PAD)
    in_s = s_lane < S
    in_q = q_lane < Q
    in_sq = in_s[:, None] & in_q[None, :]
    sq_offsets = (token * S + s_lane[:, None]) * Q + q_lane[None, :]
    u_tok = tl.load(u_ptr + sq_offsets, mask=in_sq, other=0.0)
    w_tok = tl.load(weights_ptr + sq_offsets, mask=in_sq, other=0.0)
    w_dot_u = tl.sum(w_tok * u_tok, axis=0)

    stream_idx = token * S + s
    w_s = tl.load(weights_ptr + stream_idx * Q + q_lane, mask=in_q, other=0.0)
    u_s = tl.load(u_ptr + stream_idx * Q + q_lane, mask=in_q, other=0.0)
    l_s = tl.load(logits_ptr + stream_idx * Q + q_lane, mask=in_q, other=0.0)
    r_s = tl.load(inv_rms_ptr + stream_idx)
    dl_s = tl.where(in_q, w_s * (u_s - w_dot_u), 0.0)
    if STORE_DL:
        tl.store(dl_r_ptr + stream_idx * Q + q_lane, dl_s * r_s, mask=in_q)
    if B_FIN == 0:
        if not WRITE_PARTIAL:
            return
    else:
        if s < B_FIN and not WRITE_BLOCK:
            return
        if s == B_FIN and not WRITE_PARTIAL:
            return
    # With dx_hat = sum_j (w_j * g_j + alpha * dl_j * q_j), dx_hat . x_hat = sum_j (w_j * u_j + dl_j * l_j).
    coeff = (r_s * r_s / hidden) * tl.sum(w_s * u_s + dl_s * l_s, axis=0)
    scaled_dl = inv_sqrt_h * dl_s
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        if B_FIN == 0:
            x = tl.load(partial_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
        else:
            is_block = s < B_FIN
            safe_s = tl.minimum(s, B_FIN - 1).to(tl.int64)
            xb = tl.load(block_ptr + (token * B_FIN + safe_s) * hidden + cols, mask=in_col & is_block, other=0.0).to(
                tl.float32
            )
            xp = tl.load(partial_ptr + token * hidden + cols, mask=in_col & (~is_block), other=0.0).to(tl.float32)
            x = tl.where(is_block, xb, xp)
        g_tile = tl.load(
            grad_out_ptr + (token * Q + q_lane[:, None]) * hidden + cols[None, :],
            mask=in_q[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        q_tile = tl.load(
            query_ptr + q_lane[:, None] * hidden + cols[None, :],
            mask=in_q[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_hat = tl.sum(w_s[:, None] * g_tile + scaled_dl[:, None] * q_tile, axis=0)
        dx = r_s * dx_hat - coeff * x
        if B_FIN == 0:
            tl.store(dpartial_ptr + token * hidden + cols, dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)
        elif s < B_FIN:
            if WRITE_BLOCK:
                tl.store(
                    dblock_ptr + (token * B_FIN + s) * hidden + cols,
                    dx.to(dblock_ptr.dtype.element_ty),
                    mask=in_col,
                )
        elif WRITE_PARTIAL:
            tl.store(dpartial_ptr + token * hidden + cols, dx.to(dpartial_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_dquery_bwd_kernel(
    dl_r_ptr,
    block_ptr,
    partial_ptr,
    dquery_ptr,
    n_tokens,
    hidden,
    inv_sqrt_h,
    B_FIN: tl.constexpr,
    S: tl.constexpr,
    Q: tl.constexpr,
    TOK_TILE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    q_idx = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_col = cols < hidden
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t_start in range(0, n_tokens, TOK_TILE):
        toks = t_start.to(tl.int64) + tl.arange(0, TOK_TILE)
        in_tok = toks < n_tokens
        dl_p = tl.load(dl_r_ptr + (toks * S + B_FIN) * Q + q_idx, mask=in_tok, other=0.0)
        xp = tl.load(
            partial_ptr + toks[:, None] * hidden + cols[None, :],
            mask=in_tok[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(dl_p[:, None] * xp, axis=0)
        for b in tl.static_range(B_FIN):
            dl_b = tl.load(dl_r_ptr + (toks * S + b) * Q + q_idx, mask=in_tok, other=0.0)
            xb = tl.load(
                block_ptr + (toks * B_FIN + b)[:, None] * hidden + cols[None, :],
                mask=in_tok[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(dl_b[:, None] * xb, axis=0)
    tl.store(dquery_ptr + q_idx * hidden + cols, (acc * inv_sqrt_h).to(dquery_ptr.dtype.element_ty), mask=in_col)


def _attn_res_forward(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    norm_eps: float,
    *,
    save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_fin, hidden = block_states.shape[-2], block_states.shape[-1]
    n_queries = query.shape[0]
    n_tokens = partial_block_states.numel() // hidden
    n_streams = b_fin + 1
    out = torch.empty((*partial_block_states.shape[:-1], n_queries, hidden), device=query.device, dtype=torch.float32)
    if n_tokens == 0:
        empty = torch.empty(0, device=query.device, dtype=torch.float32)
        return out, empty, empty, empty
    inv_rms = torch.empty((n_tokens, n_streams), device=query.device, dtype=torch.float32)
    logits = torch.empty((n_tokens, n_streams, n_queries), device=query.device, dtype=torch.float32)
    weights = torch.empty_like(logits) if save else logits
    inv_sqrt_h = hidden**-0.5
    q_pad = _pad_lanes(n_queries)
    block_h = _norm_block(hidden)
    block_c = _combine_block(hidden)
    _attn_res_stats_fwd_kernel[(n_tokens, n_streams)](
        block_states,
        partial_block_states,
        query,
        inv_rms,
        logits,
        n_tokens,
        hidden,
        norm_eps,
        inv_sqrt_h,
        B_FIN=b_fin,
        S=n_streams,
        Q=n_queries,
        Q_PAD=q_pad,
        BLOCK_H=block_h,
    )
    _attn_res_combine_fwd_kernel[(n_tokens, triton.cdiv(hidden, block_c))](
        block_states,
        partial_block_states,
        inv_rms,
        logits,
        weights,
        out,
        n_tokens,
        hidden,
        B_FIN=b_fin,
        S=n_streams,
        S_PAD=_pad_lanes(n_streams),
        Q=n_queries,
        Q_PAD=q_pad,
        BLOCK_C=block_c,
        SAVE=save,
    )
    return out, inv_rms, logits, weights


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        require_shape(partial_block_states, (*block_states.shape[:-2], block_states.shape[-1]), "partial_block_states")
        if query.dim() != 2 or query.shape[0] < 1 or query.shape[1] != block_states.shape[-1]:
            raise ValueError(f"query of shape {tuple(query.shape)} where hidden size is {block_states.shape[-1]}")
        if query.numel() and not query.data_ptr():
            raise RuntimeError("query holds no local data, as a sharded DTensor or a meta tensor does: unshard first")
        block_c = block_states.contiguous()
        partial_c = partial_block_states.contiguous()
        query_c = query.contiguous()
        out, inv_rms, logits, weights = _attn_res_forward(block_c, partial_c, query_c, norm_eps, save=True)
        ctx.save_for_backward(block_c, partial_c, query_c, inv_rms, logits, weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        block_c, partial_c, query_c, inv_rms, logits, weights = ctx.saved_tensors
        need_block, need_partial, need_query, _ = ctx.needs_input_grad
        b_fin, hidden = block_c.shape[-2], block_c.shape[-1]
        n_queries = query_c.shape[0]
        n_tokens = partial_c.numel() // hidden
        dblock = (
            torch.empty_like(block_c)
            if (need_block and b_fin > 0)
            else (torch.zeros_like(block_c) if need_block else None)
        )
        dpartial = torch.empty_like(partial_c) if need_partial else None
        dquery = torch.empty_like(query_c) if need_query else None
        if n_tokens == 0 or not (need_block or need_partial or need_query):
            if dquery is not None:
                dquery.zero_()
            return dblock, dpartial, dquery, None

        grad_c = grad_out.contiguous()
        n_streams = b_fin + 1
        q_pad = _pad_lanes(n_queries)
        block_h = _norm_block(hidden)
        block_c_width = _combine_block(hidden)
        inv_sqrt_h = hidden**-0.5
        u = torch.empty_like(logits)
        dl_r = torch.empty_like(logits) if need_query else logits
        _attn_res_grad_u_bwd_kernel[(n_tokens, n_streams)](
            grad_c,
            block_c,
            partial_c,
            inv_rms,
            u,
            n_tokens,
            hidden,
            B_FIN=b_fin,
            S=n_streams,
            Q=n_queries,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
        )
        write_block = bool(need_block and b_fin > 0)
        _attn_res_dx_bwd_kernel[(n_tokens, n_streams)](
            grad_c,
            block_c,
            partial_c,
            query_c,
            inv_rms,
            logits,
            weights,
            u,
            dl_r,
            dblock if write_block else block_c,
            dpartial if need_partial else partial_c,
            n_tokens,
            hidden,
            inv_sqrt_h,
            B_FIN=b_fin,
            S=n_streams,
            S_PAD=_pad_lanes(n_streams),
            Q=n_queries,
            Q_PAD=q_pad,
            BLOCK_H=block_h,
            WRITE_BLOCK=write_block,
            WRITE_PARTIAL=bool(need_partial),
            STORE_DL=bool(need_query),
        )
        if need_query:
            _attn_res_dquery_bwd_kernel[(n_queries, triton.cdiv(hidden, block_c_width))](
                dl_r,
                block_c,
                partial_c,
                dquery,
                n_tokens,
                hidden,
                inv_sqrt_h,
                B_FIN=b_fin,
                S=n_streams,
                Q=n_queries,
                TOK_TILE=_DQUERY_TOKENS,
                BLOCK_C=block_c_width,
            )
        return dblock, dpartial, dquery, None


@torch.compiler.disable
def attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """``softmax(norm(cat(block, partial)) @ query.T / sqrt(H), dim=-2).T @ norm(cat(block, partial))`` in fp32,
    returning ``[..., Q, H]``. Saves no ``fp32`` stream stack, and skips backward state outside autograd."""
    if torch.is_grad_enabled() and (
        block_states.requires_grad or partial_block_states.requires_grad or query.requires_grad
    ):
        return _AttentionResidual.apply(block_states, partial_block_states, query, norm_eps)
    require_shape(partial_block_states, (*block_states.shape[:-2], block_states.shape[-1]), "partial_block_states")
    if query.dim() != 2 or query.shape[0] < 1 or query.shape[1] != block_states.shape[-1]:
        raise ValueError(f"query of shape {tuple(query.shape)} where hidden size is {block_states.shape[-1]}")
    if query.numel() and not query.data_ptr():
        raise RuntimeError("query holds no local data, as a sharded DTensor or a meta tensor does: unshard first")
    return _attn_res_forward(
        block_states.contiguous(), partial_block_states.contiguous(), query.contiguous(), norm_eps, save=False
    )[0]


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_norm_fwd_kernel(h_ptr, m_ptr, out_ptr, rstd_ptr, n_tokens, hidden, eps, BLOCK_H: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1)
    is_m = lane == 1
    squares = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        xh = tl.load(h_ptr + token * hidden + cols, mask=in_col & (~is_m), other=0.0).to(tl.float32)
        xm = tl.load(m_ptr + token * hidden + cols, mask=in_col & is_m, other=0.0).to(tl.float32)
        x = tl.where(is_m, xm, xh)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + token * 2 + lane, rstd)
    out_base = (token * 2 + lane) * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        xh = tl.load(h_ptr + token * hidden + cols, mask=in_col & (~is_m), other=0.0).to(tl.float32)
        xm = tl.load(m_ptr + token * hidden + cols, mask=in_col & is_m, other=0.0).to(tl.float32)
        x = tl.where(is_m, xm, xh)
        tl.store(out_ptr + out_base + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_norm_bwd_kernel(
    grad_ptr,
    h_ptr,
    m_ptr,
    rstd_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    hidden,
    BLOCK_H: tl.constexpr,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1)
    if lane == 0 and not WRITE_H:
        return
    if lane == 1 and not WRITE_M:
        return
    is_m = lane == 1
    rstd = tl.load(rstd_ptr + token * 2 + lane)
    grad_base = (token * 2 + lane) * hidden
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        xh = tl.load(h_ptr + token * hidden + cols, mask=in_col & (~is_m), other=0.0).to(tl.float32)
        xm = tl.load(m_ptr + token * hidden + cols, mask=in_col & is_m, other=0.0).to(tl.float32)
        x = tl.where(is_m, xm, xh)
        grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot += grad * x
    coeff = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        in_col = cols < hidden
        xh = tl.load(h_ptr + token * hidden + cols, mask=in_col & (~is_m), other=0.0).to(tl.float32)
        xm = tl.load(m_ptr + token * hidden + cols, mask=in_col & is_m, other=0.0).to(tl.float32)
        x = tl.where(is_m, xm, xh)
        grad = tl.load(grad_ptr + grad_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = grad * rstd - x * coeff
        if lane == 0:
            if WRITE_H:
                tl.store(dh_ptr + token * hidden + cols, dx.to(dh_ptr.dtype.element_ty), mask=in_col)
        elif WRITE_M:
            tl.store(dm_ptr + token * hidden + cols, dx.to(dm_ptr.dtype.element_ty), mask=in_col)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        require_shape(message, tuple(hidden_states.shape), "message")
        h_c, m_c = hidden_states.contiguous(), message.contiguous()
        hidden = h_c.shape[-1]
        n_tokens = h_c.numel() // hidden
        out = torch.empty((*h_c.shape[:-1], 2 * hidden), device=h_c.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens, 2), device=h_c.device, dtype=torch.float32)
        if n_tokens > 0:
            _dual_norm_fwd_kernel[(n_tokens, 2)](
                h_c, m_c, out, rstd, n_tokens, hidden, eps, BLOCK_H=_norm_block(hidden)
            )
        ctx.save_for_backward(h_c, m_c, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_c, m_c, rstd = ctx.saved_tensors
        need_h, need_m, _, _ = ctx.needs_input_grad
        hidden = h_c.shape[-1]
        n_tokens = h_c.numel() // hidden
        dh = torch.empty_like(h_c) if need_h else None
        dm = torch.empty_like(m_c) if need_m else None
        if n_tokens > 0 and (need_h or need_m):
            _dual_norm_bwd_kernel[(n_tokens, 2)](
                grad_out.contiguous(),
                h_c,
                m_c,
                rstd,
                dh if need_h else h_c,
                dm if need_m else m_c,
                n_tokens,
                hidden,
                BLOCK_H=_norm_block(hidden),
                WRITE_H=bool(need_h),
                WRITE_M=bool(need_m),
            )
        return dh, dm, None, None


@torch.compiler.disable
def dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``cat([unweighted_rms_norm(hidden_states), unweighted_rms_norm(message)], dim=-1).to(out_dtype)`` in one launch."""
    return _DualRMSNormCat.apply(hidden_states, message, eps, out_dtype)


@triton.jit(do_not_specialize=["n_elems"])
def _tanh_gate_fwd_kernel(fg_ptr, mg_ptr, h_ptr, m_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elems
    fg = tanh(tl.load(fg_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(mg_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _tanh_gate_bwd_kernel(
    dout_ptr,
    fg_ptr,
    mg_ptr,
    h_ptr,
    m_ptr,
    dfg_ptr,
    dmg_ptr,
    dh_ptr,
    dm_ptr,
    n_elems,
    BLOCK: tl.constexpr,
    WRITE_FG: tl.constexpr,
    WRITE_MG: tl.constexpr,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elems
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(fg_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(mg_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    if WRITE_FG:
        dfg = -dout * h * (1.0 - fg * fg)
        tl.store(dfg_ptr + idx, dfg.to(dfg_ptr.dtype.element_ty), mask=mask)
    if WRITE_MG:
        dmg = dout * m * (1.0 - mg * mg)
        tl.store(dmg_ptr + idx, dmg.to(dmg_ptr.dtype.element_ty), mask=mask)
    if WRITE_H:
        tl.store(dh_ptr + idx, (dout * (1.0 - fg)).to(dh_ptr.dtype.element_ty), mask=mask)
    if WRITE_M:
        tl.store(dm_ptr + idx, (dout * mg).to(dm_ptr.dtype.element_ty), mask=mask)


class _TanhGateCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        forget_raw: torch.Tensor,
        message_raw: torch.Tensor,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
    ) -> torch.Tensor:
        shape = tuple(hidden_states.shape)
        require_shape(forget_raw, shape, "forget_raw")
        require_shape(message_raw, shape, "message_raw")
        require_shape(message, shape, "message")
        fg_c, mg_c, h_c, m_c = (t.contiguous() for t in (forget_raw, message_raw, hidden_states, message))
        n_elems = h_c.numel()
        out = torch.empty(shape, device=h_c.device, dtype=torch.float32)
        if n_elems > 0:
            _tanh_gate_fwd_kernel[(triton.cdiv(n_elems, _ELEM_BLOCK),)](
                fg_c, mg_c, h_c, m_c, out, n_elems, BLOCK=_ELEM_BLOCK
            )
        ctx.save_for_backward(fg_c, mg_c, h_c, m_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        fg_c, mg_c, h_c, m_c = ctx.saved_tensors
        need_fg, need_mg, need_h, need_m = ctx.needs_input_grad
        n_elems = h_c.numel()
        dfg = torch.empty_like(fg_c) if need_fg else None
        dmg = torch.empty_like(mg_c) if need_mg else None
        dh = torch.empty_like(h_c) if need_h else None
        dm = torch.empty_like(m_c) if need_m else None
        if n_elems > 0 and (need_fg or need_mg or need_h or need_m):
            _tanh_gate_bwd_kernel[(triton.cdiv(n_elems, _ELEM_BLOCK),)](
                grad_out.contiguous(),
                fg_c,
                mg_c,
                h_c,
                m_c,
                dfg if need_fg else fg_c,
                dmg if need_mg else mg_c,
                dh if need_h else h_c,
                dm if need_m else m_c,
                n_elems,
                BLOCK=_ELEM_BLOCK,
                WRITE_FG=bool(need_fg),
                WRITE_MG=bool(need_mg),
                WRITE_H=bool(need_h),
                WRITE_M=bool(need_m),
            )
        return dfg, dmg, dh, dm


@torch.compiler.disable
def tanh_gate_combine(
    forget_raw: torch.Tensor,
    message_raw: torch.Tensor,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_raw)) * hidden_states.float() + tanh(message_raw) * message.float()`` in fp32."""
    return _TanhGateCombine.apply(forget_raw, message_raw, hidden_states, message)


@triton.jit(do_not_specialize=["n_tokens"])
def _packed_tanh_gate_fwd_kernel(both_ptr, h_ptr, m_ptr, out_ptr, n_tokens, hidden: tl.constexpr, BLOCK_H: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    base_both = token * (2 * hidden)
    base_hm = token * hidden
    fg = tanh(tl.load(both_ptr + base_both + cols, mask=in_col, other=0.0).to(tl.float32))
    mg = tanh(tl.load(both_ptr + base_both + hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + base_hm + cols, mask=in_col, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + base_hm + cols, mask=in_col, other=0.0).to(tl.float32)
    tl.store(out_ptr + base_hm + cols, (1.0 - fg) * h + mg * m, mask=in_col)


@triton.jit(do_not_specialize=["n_tokens"])
def _packed_tanh_gate_bwd_kernel(
    dout_ptr,
    both_ptr,
    h_ptr,
    m_ptr,
    dboth_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_BOTH: tl.constexpr,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    in_col = cols < hidden
    base_both = token * (2 * hidden)
    base_hm = token * hidden
    dout = tl.load(dout_ptr + base_hm + cols, mask=in_col, other=0.0).to(tl.float32)
    fg = tanh(tl.load(both_ptr + base_both + cols, mask=in_col, other=0.0).to(tl.float32))
    mg = tanh(tl.load(both_ptr + base_both + hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + base_hm + cols, mask=in_col, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + base_hm + cols, mask=in_col, other=0.0).to(tl.float32)
    if WRITE_BOTH:
        dfg = -dout * h * (1.0 - fg * fg)
        dmg = dout * m * (1.0 - mg * mg)
        tl.store(dboth_ptr + base_both + cols, dfg.to(dboth_ptr.dtype.element_ty), mask=in_col)
        tl.store(dboth_ptr + base_both + hidden + cols, dmg.to(dboth_ptr.dtype.element_ty), mask=in_col)
    if WRITE_H:
        tl.store(dh_ptr + base_hm + cols, (dout * (1.0 - fg)).to(dh_ptr.dtype.element_ty), mask=in_col)
    if WRITE_M:
        tl.store(dm_ptr + base_hm + cols, (dout * mg).to(dm_ptr.dtype.element_ty), mask=in_col)


class _PackedTanhGateCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        both_raw: torch.Tensor,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
    ) -> torch.Tensor:
        shape = tuple(hidden_states.shape)
        hidden = shape[-1]
        require_shape(both_raw, (*shape[:-1], 2 * hidden), "both_raw")
        require_shape(message, shape, "message")
        both_c, h_c, m_c = (t.contiguous() for t in (both_raw, hidden_states, message))
        n_tokens = h_c.numel() // hidden
        out = torch.empty(shape, device=h_c.device, dtype=torch.float32)
        block_h = _norm_block(hidden)
        if n_tokens > 0:
            _packed_tanh_gate_fwd_kernel[(n_tokens, triton.cdiv(hidden, block_h))](
                both_c, h_c, m_c, out, n_tokens, hidden, BLOCK_H=block_h
            )
        ctx.block_h = block_h
        ctx.save_for_backward(both_c, h_c, m_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        both_c, h_c, m_c = ctx.saved_tensors
        need_both, need_h, need_m = ctx.needs_input_grad
        hidden = h_c.shape[-1]
        n_tokens = h_c.numel() // hidden
        dboth = torch.empty_like(both_c) if need_both else None
        dh = torch.empty_like(h_c) if need_h else None
        dm = torch.empty_like(m_c) if need_m else None
        if n_tokens > 0 and (need_both or need_h or need_m):
            _packed_tanh_gate_bwd_kernel[(n_tokens, triton.cdiv(hidden, ctx.block_h))](
                grad_out.contiguous(),
                both_c,
                h_c,
                m_c,
                dboth if need_both else both_c,
                dh if need_h else h_c,
                dm if need_m else m_c,
                n_tokens,
                hidden,
                BLOCK_H=ctx.block_h,
                WRITE_BOTH=bool(need_both),
                WRITE_H=bool(need_h),
                WRITE_M=bool(need_m),
            )
        return dboth, dh, dm


@torch.compiler.disable
def packed_tanh_gate_combine(
    both_raw: torch.Tensor,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(both_raw[..., :H])) * hidden_states.float() + tanh(both_raw[..., H:]) * message.float()`` in fp32."""
    return _PackedTanhGateCombine.apply(both_raw, hidden_states, message)


def warm_attention_residual_kernel(
    device: torch.device,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    query_dtype: torch.dtype,
    b_fin: int,
    n_queries: int,
    hidden: int,
    norm_eps: float,
    *,
    train_query: bool,
) -> None:
    """Compile one attention-residual shape forward and backward on one token. Rank-local."""
    block = torch.zeros((1, b_fin, hidden), device=device, dtype=block_dtype, requires_grad=True)
    partial = torch.zeros((1, hidden), device=device, dtype=partial_dtype, requires_grad=True)
    query = torch.zeros((n_queries, hidden), device=device, dtype=query_dtype, requires_grad=train_query)
    out = attention_residual(block, partial, query, norm_eps)
    inputs = (block, partial, query) if train_query else (block, partial)
    torch.autograd.grad(out, inputs, torch.ones_like(out))
    # Also warm the no-grad forward (SAVE=False), which checkpointed outer passes run.
    with torch.no_grad():
        attention_residual(block, partial, query, norm_eps)


def warm_message_gate_kernels(
    device: torch.device,
    hidden_dtype: torch.dtype,
    message_dtype: torch.dtype,
    proj_dtype: torch.dtype,
    gate_raw_dtype: torch.dtype,
    hidden: int,
    eps: float,
) -> None:
    """Compile the dual RMS-norm and tanh-gate combine forward and backward on one token. Rank-local."""
    h = torch.zeros((1, hidden), device=device, dtype=hidden_dtype, requires_grad=True)
    m = torch.zeros((1, hidden), device=device, dtype=message_dtype, requires_grad=True)
    cat_normed = dual_rms_norm_cat(h, m, eps, proj_dtype)
    torch.autograd.grad(cat_normed, (h, m), torch.ones_like(cat_normed))
    fg = torch.zeros((1, hidden), device=device, dtype=gate_raw_dtype, requires_grad=True)
    mg = torch.zeros((1, hidden), device=device, dtype=gate_raw_dtype, requires_grad=True)
    combined = tanh_gate_combine(fg, mg, h, m)
    torch.autograd.grad(combined, (fg, mg, h, m), torch.ones_like(combined))
    both = torch.zeros((1, 2 * hidden), device=device, dtype=proj_dtype, requires_grad=True)
    packed_combined = packed_tanh_gate_combine(both, h, m)
    torch.autograd.grad(packed_combined, (both, h, m), torch.ones_like(packed_combined))
