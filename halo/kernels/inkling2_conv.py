"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini channel-last short convolutions and attention sink scaling:

- :func:`short_conv1d`: depthwise causal ``Inkling2[Loop]ShortConvolution`` directly on ``[B, S, D]`` tensors,
  honoring ``conv_mask`` padding zeroes and ``document_positions`` packed-document boundaries without ``[B, D, S]``
  transposes, ``fp32`` sequence buffers, or ``torch.nonzero`` host synchronizations.
- :func:`dynamic_short_conv1d`: per-head dynamic + static ``Inkling2[Loop]DynamicShortConvolution`` directly on
  ``[B, S, D]`` without ``[B, S, H, K]`` ``unfold`` materialization.
- :func:`sink_scale_transpose`: post-FlexAttention ``out * sigmoid(lse - sink)`` scaling fused with the
  ``[B, H, Q, D] -> [B, Q, H, D]`` output layout transpose.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_CONV_BLOCK_D = 256
_DW_BLOCK_D = 128


def _pow2_block(dim: int) -> int:
    return max(16, triton.next_power_of_2(dim))


@triton.jit(do_not_specialize=["batch", "seq_len"])
def _short_conv1d_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    mask_ptr,
    doc_ptr,
    out_ptr,
    batch,
    seq_len,
    hidden: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    b = pid_bt // seq_len
    t = pid_bt % seq_len

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden

    x_self = tl.load(x_ptr + pid_bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) if HAS_BIAS else tl.zeros([BLOCK_D], tl.float32)

    pos_t = tl.load(doc_ptr + t).to(tl.int32) if HAS_DOC else seq_len

    for lag in tl.static_range(0, K):
        valid_t = (t >= lag) & (pos_t >= lag) if HAS_DOC else (t >= lag)
        src_t = tl.maximum(t - lag, 0)
        src_bt = b * seq_len + src_t
        m_src = (tl.load(mask_ptr + src_bt, mask=valid_t, other=0) != 0).to(tl.float32) if HAS_MASK else 1.0
        x_src = tl.load(x_ptr + src_bt * hidden + offs_d, mask=valid_t & mask_d, other=0.0).to(tl.float32)
        w_tap = tl.load(w_ptr + offs_d * K + (K - 1 - lag), mask=mask_d, other=0.0).to(tl.float32)
        acc += tl.where(valid_t, w_tap * (m_src * x_src), 0.0)

    out = (acc + x_self) * inv_scale
    tl.store(out_ptr + pid_bt * hidden + offs_d, out.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["batch", "seq_len"])
def _short_conv1d_bwd_dx_kernel(
    dout_ptr,
    w_ptr,
    mask_ptr,
    doc_ptr,
    dx_ptr,
    batch,
    seq_len,
    hidden: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    b = pid_bt // seq_len
    t = pid_bt % seq_len

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden

    g_self = tl.load(dout_ptr + pid_bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32) * inv_scale
    m_self = (tl.load(mask_ptr + pid_bt) != 0).to(tl.float32) if HAS_MASK else 1.0

    conv_acc = tl.zeros([BLOCK_D], tl.float32)
    for lag in tl.static_range(0, K):
        dst_t = t + lag
        in_bounds = dst_t < seq_len
        if HAS_DOC:
            pos_dst = tl.load(doc_ptr + tl.minimum(dst_t, seq_len - 1), mask=in_bounds, other=-1).to(tl.int32)
            valid_u = in_bounds & (pos_dst >= lag)
        else:
            valid_u = in_bounds
        dst_bt = b * seq_len + tl.minimum(dst_t, seq_len - 1)
        g_dst = tl.load(dout_ptr + dst_bt * hidden + offs_d, mask=valid_u & mask_d, other=0.0).to(tl.float32) * inv_scale
        w_tap = tl.load(w_ptr + offs_d * K + (K - 1 - lag), mask=mask_d, other=0.0).to(tl.float32)
        conv_acc += tl.where(valid_u, w_tap * g_dst, 0.0)

    dx = g_self + m_self * conv_acc
    tl.store(dx_ptr + pid_bt * hidden + offs_d, dx.to(dx_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=["batch", "seq_len", "chunk_bt"])
def _short_conv1d_bwd_dw_kernel(
    dout_ptr,
    x_ptr,
    mask_ptr,
    doc_ptr,
    dw_part_ptr,
    db_part_ptr,
    batch,
    seq_len,
    chunk_bt,
    hidden: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    WRITE_DW: tl.constexpr,
    WRITE_DB: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden

    total_bt = batch * seq_len
    bt_start = pid_s * chunk_bt
    bt_end = tl.minimum(total_bt, bt_start + chunk_bt)

    db_acc = tl.zeros([BLOCK_D], tl.float32)
    if WRITE_DB and not WRITE_DW:
        for bt in range(bt_start, bt_end):
            g = tl.load(dout_ptr + bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32) * inv_scale
            db_acc += g
        tl.store(db_part_ptr + pid_s * hidden + offs_d, db_acc, mask=mask_d)
        return

    for lag in tl.static_range(0, K):
        dw_acc = tl.zeros([BLOCK_D], tl.float32)
        for bt in range(bt_start, bt_end):
            b = bt // seq_len
            t = bt % seq_len
            g = tl.load(dout_ptr + bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32) * inv_scale
            if lag == 0 and WRITE_DB:
                db_acc += g
            pos_t = tl.load(doc_ptr + t).to(tl.int32) if HAS_DOC else seq_len
            valid_t = (t >= lag) & (pos_t >= lag) if HAS_DOC else (t >= lag)
            if valid_t:
                src_bt = b * seq_len + (t - lag)
                m_src = (tl.load(mask_ptr + src_bt) != 0).to(tl.float32) if HAS_MASK else 1.0
                x_src = tl.load(x_ptr + src_bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dw_acc += g * (m_src * x_src)
        if WRITE_DW:
            tl.store(dw_part_ptr + (pid_s * hidden + offs_d) * K + (K - 1 - lag), dw_acc, mask=mask_d)
    if WRITE_DB:
        tl.store(db_part_ptr + pid_s * hidden + offs_d, db_acc, mask=mask_d)


class _ShortConv1d(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        mask_u8: torch.Tensor | None,
        doc_pos_i32: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, hidden = hidden_states.shape
        kernel_size = weight.shape[1]
        x_c = hidden_states.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        if x_c.numel() > 0:
            grid = (batch * seq_len, triton.cdiv(hidden, _CONV_BLOCK_D))
            _short_conv1d_fwd_kernel[grid](
                x_c,
                w_c,
                b_c if b_c is not None else x_c,
                mask_u8 if mask_u8 is not None else x_c,
                doc_pos_i32 if doc_pos_i32 is not None else x_c,
                out,
                batch,
                seq_len,
                hidden,
                inv_scale,
                K=kernel_size,
                HAS_BIAS=b_c is not None,
                HAS_MASK=mask_u8 is not None,
                HAS_DOC=doc_pos_i32 is not None,
                BLOCK_D=_CONV_BLOCK_D,
            )
        ctx.inv_scale = inv_scale
        ctx.kernel_size = kernel_size
        ctx.has_bias = b_c is not None
        ctx.has_mask = mask_u8 is not None
        ctx.has_doc = doc_pos_i32 is not None
        ctx.save_for_backward(
            x_c if (weight.requires_grad or (bias is not None and bias.requires_grad)) else torch.empty(0, device=x_c.device),
            w_c,
            b_c if b_c is not None else torch.empty(0, device=x_c.device),
            mask_u8 if mask_u8 is not None else torch.empty(0, device=x_c.device, dtype=torch.uint8),
            doc_pos_i32 if doc_pos_i32 is not None else torch.empty(0, device=x_c.device, dtype=torch.int32),
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_saved, w_c, b_saved, mask_saved, doc_saved = ctx.saved_tensors
        need_x, need_w, need_b, _, _ = ctx.needs_input_grad
        need_b = bool(need_b and ctx.has_bias)
        dout_c = grad_out.contiguous()
        batch, seq_len, hidden = dout_c.shape
        mask_u8 = mask_saved if ctx.has_mask else None
        doc_pos = doc_saved if ctx.has_doc else None

        dx = torch.empty_like(dout_c) if need_x else None
        if need_x and dout_c.numel() > 0:
            grid = (batch * seq_len, triton.cdiv(hidden, _CONV_BLOCK_D))
            _short_conv1d_bwd_dx_kernel[grid](
                dout_c,
                w_c,
                mask_u8 if mask_u8 is not None else dout_c,
                doc_pos if doc_pos is not None else dout_c,
                dx,
                batch,
                seq_len,
                hidden,
                ctx.inv_scale,
                K=ctx.kernel_size,
                HAS_MASK=ctx.has_mask,
                HAS_DOC=ctx.has_doc,
                BLOCK_D=_CONV_BLOCK_D,
            )

        dw = None
        db = None
        if (need_w or need_b) and dout_c.numel() > 0:
            total_bt = batch * seq_len
            split_bt = max(1, min(32, triton.cdiv(total_bt, 128)))
            chunk_bt = triton.cdiv(total_bt, split_bt)
            dw_part = (
                torch.empty((split_bt, hidden, ctx.kernel_size), device=dout_c.device, dtype=torch.float32)
                if need_w
                else dout_c
            )
            db_part = (
                torch.empty((split_bt, hidden), device=dout_c.device, dtype=torch.float32) if need_b else dout_c
            )
            grid_dw = (triton.cdiv(hidden, _DW_BLOCK_D), split_bt)
            _short_conv1d_bwd_dw_kernel[grid_dw](
                dout_c,
                x_saved,
                mask_u8 if mask_u8 is not None else dout_c,
                doc_pos if doc_pos is not None else dout_c,
                dw_part,
                db_part,
                batch,
                seq_len,
                chunk_bt,
                hidden,
                ctx.inv_scale,
                K=ctx.kernel_size,
                WRITE_DW=bool(need_w),
                WRITE_DB=bool(need_b),
                HAS_MASK=ctx.has_mask,
                HAS_DOC=ctx.has_doc,
                BLOCK_D=_DW_BLOCK_D,
            )
            if need_w:
                dw = dw_part.sum(dim=0).to(w_c.dtype)
            if need_b:
                db = db_part.sum(dim=0).to(b_saved.dtype)
        elif need_w or need_b:
            dw = torch.zeros_like(w_c) if need_w else None
            db = torch.zeros_like(b_saved) if need_b else None
        return dx, dw, db, None, None


@torch.compiler.disable
def short_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    mask_u8: torch.Tensor | None,
    doc_pos_i32: torch.Tensor | None,
) -> torch.Tensor:
    """Channel-last depthwise causal short convolution ``[B, S, D]``."""
    return _ShortConv1d.apply(hidden_states, weight, bias, mask_u8, doc_pos_i32)


@triton.jit(do_not_specialize=["batch", "seq_len"])
def _dyn_short_conv1d_fwd_kernel(
    x_ptr,
    sw_ptr,
    dyn_ptr,
    mask_ptr,
    doc_ptr,
    out_ptr,
    batch,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // seq_len
    t = pid_bt % seq_len
    hidden: tl.constexpr = num_heads * head_dim

    offs_hd = tl.arange(0, BLOCK_HD)
    mask_hd = offs_hd < head_dim
    d_idx = pid_h * head_dim + offs_hd

    x_self = tl.load(x_ptr + pid_bt * hidden + d_idx, mask=mask_hd, other=0.0).to(tl.float32)
    pos_t = tl.load(doc_ptr + t).to(tl.int32) if HAS_DOC else seq_len

    acc = tl.zeros([BLOCK_HD], tl.float32)
    for lag in tl.static_range(0, K):
        valid_t = (t >= lag) & (pos_t >= lag) if HAS_DOC else (t >= lag)
        src_t = tl.maximum(t - lag, 0)
        src_bt = b * seq_len + src_t
        m_src = (tl.load(mask_ptr + src_bt, mask=valid_t, other=0) != 0).to(tl.float32) if HAS_MASK else 1.0
        x_src = tl.load(x_ptr + src_bt * hidden + d_idx, mask=valid_t & mask_hd, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + lag * hidden + d_idx, mask=mask_hd, other=0.0).to(tl.float32)
        dw = tl.load(dyn_ptr + (pid_bt * num_heads + pid_h) * K + lag).to(tl.float32)
        acc += tl.where(valid_t, (sw + dw) * (m_src * x_src), 0.0)

    out = (acc + x_self) * inv_scale
    tl.store(out_ptr + pid_bt * hidden + d_idx, out.to(out_ptr.dtype.element_ty), mask=mask_hd)


@triton.jit(do_not_specialize=["batch", "seq_len"])
def _dyn_short_conv1d_bwd_kernel(
    dout_ptr,
    x_ptr,
    sw_ptr,
    dyn_ptr,
    mask_ptr,
    doc_ptr,
    dx_ptr,
    ddyn_ptr,
    batch,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    WRITE_DX: tl.constexpr,
    WRITE_DDYN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bt // seq_len
    t = pid_bt % seq_len
    hidden: tl.constexpr = num_heads * head_dim

    offs_hd = tl.arange(0, BLOCK_HD)
    mask_hd = offs_hd < head_dim
    d_idx = pid_h * head_dim + offs_hd

    g_self = tl.load(dout_ptr + pid_bt * hidden + d_idx, mask=mask_hd, other=0.0).to(tl.float32) * inv_scale

    if WRITE_DDYN:
        pos_t = tl.load(doc_ptr + t).to(tl.int32) if HAS_DOC else seq_len
        for lag in tl.static_range(0, K):
            valid_t = (t >= lag) & (pos_t >= lag) if HAS_DOC else (t >= lag)
            src_t = tl.maximum(t - lag, 0)
            src_bt = b * seq_len + src_t
            m_src = (tl.load(mask_ptr + src_bt, mask=valid_t, other=0) != 0).to(tl.float32) if HAS_MASK else 1.0
            x_src = tl.load(x_ptr + src_bt * hidden + d_idx, mask=valid_t & mask_hd, other=0.0).to(tl.float32)
            ddyn_val = tl.where(valid_t, tl.sum(g_self * (m_src * x_src), axis=0), 0.0)
            tl.store(ddyn_ptr + (pid_bt * num_heads + pid_h) * K + lag, ddyn_val.to(ddyn_ptr.dtype.element_ty))

    if WRITE_DX:
        m_self = (tl.load(mask_ptr + pid_bt) != 0).to(tl.float32) if HAS_MASK else 1.0
        conv_acc = tl.zeros([BLOCK_HD], tl.float32)
        for lag in tl.static_range(0, K):
            dst_t = t + lag
            in_bounds = dst_t < seq_len
            if HAS_DOC:
                pos_dst = tl.load(doc_ptr + tl.minimum(dst_t, seq_len - 1), mask=in_bounds, other=-1).to(tl.int32)
                valid_u = in_bounds & (pos_dst >= lag)
            else:
                valid_u = in_bounds
            dst_bt = b * seq_len + tl.minimum(dst_t, seq_len - 1)
            g_dst = (
                tl.load(dout_ptr + dst_bt * hidden + d_idx, mask=valid_u & mask_hd, other=0.0).to(tl.float32)
                * inv_scale
            )
            sw = tl.load(sw_ptr + lag * hidden + d_idx, mask=mask_hd, other=0.0).to(tl.float32)
            dw = tl.load(dyn_ptr + (dst_bt * num_heads + pid_h) * K + lag, mask=valid_u, other=0.0).to(tl.float32)
            conv_acc += tl.where(valid_u, (sw + dw) * g_dst, 0.0)
        dx = g_self + m_self * conv_acc
        tl.store(dx_ptr + pid_bt * hidden + d_idx, dx.to(dx_ptr.dtype.element_ty), mask=mask_hd)


@triton.jit(do_not_specialize=["batch", "seq_len", "chunk_bt"])
def _dyn_short_conv1d_bwd_dsw_kernel(
    dout_ptr,
    x_ptr,
    mask_ptr,
    doc_ptr,
    dsw_part_ptr,
    batch,
    seq_len,
    chunk_bt,
    hidden: tl.constexpr,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DOC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden
    total_bt = batch * seq_len
    bt_start = pid_s * chunk_bt
    bt_end = tl.minimum(total_bt, bt_start + chunk_bt)
    for lag in tl.static_range(0, K):
        acc = tl.zeros([BLOCK_D], tl.float32)
        for bt in range(bt_start, bt_end):
            b = bt // seq_len
            t = bt % seq_len
            pos_t = tl.load(doc_ptr + t).to(tl.int32) if HAS_DOC else seq_len
            valid_t = (t >= lag) & (pos_t >= lag) if HAS_DOC else (t >= lag)
            if valid_t:
                src_bt = b * seq_len + (t - lag)
                g = tl.load(dout_ptr + bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32) * inv_scale
                m_src = (tl.load(mask_ptr + src_bt) != 0).to(tl.float32) if HAS_MASK else 1.0
                x_src = tl.load(x_ptr + src_bt * hidden + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                acc += g * (m_src * x_src)
        tl.store(dsw_part_ptr + (pid_s * K + lag) * hidden + offs_d, acc, mask=mask_d)


class _DynamicShortConv1d(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        static_weight: torch.Tensor,
        dyn_weights: torch.Tensor,
        mask_u8: torch.Tensor | None,
        doc_pos_i32: torch.Tensor | None,
        num_heads: int,
    ) -> torch.Tensor:
        batch, seq_len, hidden = hidden_states.shape
        kernel_size = static_weight.shape[0]
        head_dim = hidden // num_heads
        x_c = hidden_states.contiguous()
        sw_c = static_weight.contiguous()
        dyn_c = dyn_weights.contiguous()
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
        block_hd = _pow2_block(head_dim)
        if x_c.numel() > 0:
            grid = (batch * seq_len, num_heads)
            _dyn_short_conv1d_fwd_kernel[grid](
                x_c,
                sw_c,
                dyn_c,
                mask_u8 if mask_u8 is not None else x_c,
                doc_pos_i32 if doc_pos_i32 is not None else x_c,
                out,
                batch,
                seq_len,
                num_heads,
                head_dim,
                inv_scale,
                K=kernel_size,
                HAS_MASK=mask_u8 is not None,
                HAS_DOC=doc_pos_i32 is not None,
                BLOCK_HD=block_hd,
            )
        ctx.inv_scale = inv_scale
        ctx.kernel_size = kernel_size
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.block_hd = block_hd
        ctx.has_mask = mask_u8 is not None
        ctx.has_doc = doc_pos_i32 is not None
        ctx.save_for_backward(
            x_c,
            sw_c,
            dyn_c,
            mask_u8 if mask_u8 is not None else torch.empty(0, device=x_c.device, dtype=torch.uint8),
            doc_pos_i32 if doc_pos_i32 is not None else torch.empty(0, device=x_c.device, dtype=torch.int32),
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dyn_c, mask_saved, doc_saved = ctx.saved_tensors
        need_x, need_sw, need_dyn, _, _, _ = ctx.needs_input_grad
        dout_c = grad_out.contiguous()
        batch, seq_len, hidden = dout_c.shape
        mask_u8 = mask_saved if ctx.has_mask else None
        doc_pos = doc_saved if ctx.has_doc else None

        dx = torch.empty_like(x_c) if need_x else None
        ddyn = torch.empty_like(dyn_c) if need_dyn else None
        if (need_x or need_dyn) and dout_c.numel() > 0:
            grid = (batch * seq_len, ctx.num_heads)
            _dyn_short_conv1d_bwd_kernel[grid](
                dout_c,
                x_c,
                sw_c,
                dyn_c,
                mask_u8 if mask_u8 is not None else dout_c,
                doc_pos if doc_pos is not None else dout_c,
                dx if need_x else x_c,
                ddyn if need_dyn else dyn_c,
                batch,
                seq_len,
                ctx.num_heads,
                ctx.head_dim,
                ctx.inv_scale,
                K=ctx.kernel_size,
                WRITE_DX=bool(need_x),
                WRITE_DDYN=bool(need_dyn),
                HAS_MASK=ctx.has_mask,
                HAS_DOC=ctx.has_doc,
                BLOCK_HD=ctx.block_hd,
            )

        dsw = None
        if need_sw and dout_c.numel() > 0:
            total_bt = batch * seq_len
            split_bt = max(1, min(32, triton.cdiv(total_bt, 128)))
            chunk_bt = triton.cdiv(total_bt, split_bt)
            dsw_part = torch.empty((split_bt, ctx.kernel_size, hidden), device=dout_c.device, dtype=torch.float32)
            grid_sw = (triton.cdiv(hidden, _DW_BLOCK_D), split_bt)
            _dyn_short_conv1d_bwd_dsw_kernel[grid_sw](
                dout_c,
                x_c,
                mask_u8 if mask_u8 is not None else dout_c,
                doc_pos if doc_pos is not None else dout_c,
                dsw_part,
                batch,
                seq_len,
                chunk_bt,
                hidden,
                ctx.inv_scale,
                K=ctx.kernel_size,
                HAS_MASK=ctx.has_mask,
                HAS_DOC=ctx.has_doc,
                BLOCK_D=_DW_BLOCK_D,
            )
            dsw = dsw_part.sum(dim=0).to(sw_c.dtype)
        elif need_sw:
            dsw = torch.zeros_like(sw_c)
        return dx, dsw, ddyn, None, None, None


@torch.compiler.disable
def dynamic_short_conv1d(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dyn_weights: torch.Tensor,
    mask_u8: torch.Tensor | None,
    doc_pos_i32: torch.Tensor | None,
    num_heads: int,
) -> torch.Tensor:
    """Channel-last dynamic + static short causal convolution ``[B, S, D]``."""
    return _DynamicShortConv1d.apply(hidden_states, static_weight, dyn_weights, mask_u8, doc_pos_i32, num_heads)


@triton.jit(do_not_specialize=["batch", "length", "q_pad", "s_sb", "s_sh", "s_sq"])
def _sink_scale_transpose_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    y_ptr,
    batch,
    length,
    q_pad,
    s_sb,
    s_sh,
    s_sq,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bq = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bq // length
    q = pid_bq % length

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim

    bh = b * heads + pid_h
    lse = tl.load(lse_ptr + bh * q_pad + q).to(tl.float32)
    sink = tl.load(sinks_ptr + b * s_sb + pid_h * s_sh + q * s_sq).to(tl.float32)
    valid_q = lse > -1.0e30
    share = tl.where(valid_q, tl.sigmoid(lse - sink), 0.0)

    o = tl.load(out_ptr + (bh * q_pad + q) * head_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    y = tl.where(valid_q, o * share, 0.0).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + ((b * length + q) * heads + pid_h) * head_dim + offs_d, y, mask=mask_d)


@triton.jit(do_not_specialize=["batch", "length", "q_pad", "s_sb", "s_sh", "s_sq"])
def _sink_scale_transpose_bwd_kernel(
    dy_ptr,
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dout_ptr,
    dlse_ptr,
    dsinks_ptr,
    batch,
    length,
    q_pad,
    s_sb,
    s_sh,
    s_sq,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    WRITE_DOUT: tl.constexpr,
    WRITE_DLSE: tl.constexpr,
    WRITE_DSINKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bq = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = pid_bq // q_pad
    q = pid_bq % q_pad
    bh = b * heads + pid_h

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim

    if q >= length:
        if WRITE_DOUT:
            tl.store(
                dout_ptr + (bh * q_pad + q) * head_dim + offs_d,
                tl.zeros([BLOCK_D], dout_ptr.dtype.element_ty),
                mask=mask_d,
            )
        if WRITE_DLSE:
            tl.store(dlse_ptr + bh * q_pad + q, tl.full((), 0.0, dlse_ptr.dtype.element_ty))
        return

    lse = tl.load(lse_ptr + bh * q_pad + q).to(tl.float32)
    sink = tl.load(sinks_ptr + b * s_sb + pid_h * s_sh + q * s_sq).to(tl.float32)
    valid_q = lse > -1.0e30
    share = tl.where(valid_q, tl.sigmoid(lse - sink), 0.0)

    dy = tl.load(dy_ptr + ((b * length + q) * heads + pid_h) * head_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    if WRITE_DOUT:
        dout = tl.where(valid_q, dy * share, 0.0).to(dout_ptr.dtype.element_ty)
        tl.store(dout_ptr + (bh * q_pad + q) * head_dim + offs_d, dout, mask=mask_d)

    if WRITE_DLSE or WRITE_DSINKS:
        o = tl.load(out_ptr + (bh * q_pad + q) * head_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dot = tl.sum(dy * o, axis=0)
        dlse = tl.where(valid_q, dot * share * (1.0 - share), 0.0)
        if WRITE_DLSE:
            tl.store(dlse_ptr + bh * q_pad + q, dlse.to(dlse_ptr.dtype.element_ty))
        if WRITE_DSINKS:
            tl.store(dsinks_ptr + (bh * length + q), (-dlse).to(dsinks_ptr.dtype.element_ty))


class _SinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        out_bhqd: torch.Tensor,
        lse_bhq: torch.Tensor,
        sinks_bhq1: torch.Tensor,
        length: int,
    ) -> torch.Tensor:
        batch, heads, q_pad, head_dim = out_bhqd.shape
        out_c = out_bhqd.contiguous()
        lse_c = lse_bhq.contiguous()
        y = torch.empty((batch, length, heads, head_dim), device=out_c.device, dtype=out_c.dtype)
        s_sb, s_sh, s_sq, _ = sinks_bhq1.stride()
        block_d = _pow2_block(head_dim)
        if y.numel() > 0:
            grid = (batch * length, heads)
            _sink_scale_transpose_fwd_kernel[grid](
                out_c,
                lse_c,
                sinks_bhq1,
                y,
                batch,
                length,
                q_pad,
                s_sb,
                s_sh,
                s_sq,
                heads,
                head_dim,
                BLOCK_D=block_d,
            )
        ctx.length = length
        ctx.block_d = block_d
        ctx.sinks_strides = (s_sb, s_sh, s_sq)
        ctx.save_for_backward(out_c, lse_c, sinks_bhq1)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        out_c, lse_c, sinks_bhq1 = ctx.saved_tensors
        need_out, need_lse, need_sinks, _ = ctx.needs_input_grad
        batch, heads, q_pad, head_dim = out_c.shape
        length = ctx.length
        s_sb, s_sh, s_sq = ctx.sinks_strides
        dy_c = grad_y.contiguous()

        dout = torch.empty_like(out_c) if need_out else None
        dlse = torch.empty_like(lse_c) if need_lse else None
        dsinks = (
            torch.empty((batch, heads, length, 1), device=out_c.device, dtype=sinks_bhq1.dtype)
            if need_sinks
            else None
        )
        if (need_out or need_lse or need_sinks) and out_c.numel() > 0:
            grid = (batch * q_pad, heads)
            _sink_scale_transpose_bwd_kernel[grid](
                dy_c,
                out_c,
                lse_c,
                sinks_bhq1,
                dout if need_out else out_c,
                dlse if need_lse else lse_c,
                dsinks if need_sinks else out_c,
                batch,
                length,
                q_pad,
                s_sb,
                s_sh,
                s_sq,
                heads,
                head_dim,
                WRITE_DOUT=bool(need_out),
                WRITE_DLSE=bool(need_lse),
                WRITE_DSINKS=bool(need_sinks),
                BLOCK_D=ctx.block_d,
            )
        return dout, dlse, dsinks, None


@torch.compiler.disable
def sink_scale_transpose(
    out_bhqd: torch.Tensor,
    lse_bhq: torch.Tensor,
    sinks_bhq1: torch.Tensor,
    length: int,
) -> torch.Tensor:
    """Scale ``out_bhqd[:, :, :length]`` by ``sigmoid(lse - sinks)`` and write contiguous ``[B, length, H, D]``."""
    return _SinkScaleTranspose.apply(out_bhqd, lse_bhq, sinks_bhq1, length)


def warm_short_conv_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    hidden: int,
    kernel_size: int,
    *,
    has_bias: bool,
    train_weight: bool,
) -> None:
    """Pre-compile forward and backward short-convolution kernels across unmasked, padded, and packed flags."""
    x = torch.zeros((1, 4, hidden), device=device, dtype=x_dtype, requires_grad=True)
    w = torch.zeros((hidden, kernel_size), device=device, dtype=w_dtype, requires_grad=train_weight)
    b = torch.zeros((hidden,), device=device, dtype=w_dtype, requires_grad=train_weight) if has_bias else None
    mask = torch.ones((1, 4), device=device, dtype=torch.uint8)
    doc = torch.arange(4, device=device, dtype=torch.int32)
    inputs = tuple(t for t in (x, w, b) if t is not None and t.requires_grad)
    for m_arg, d_arg in ((None, None), (mask, None), (None, doc)):
        out = short_conv1d(x, w, b, m_arg, d_arg)
        if inputs:
            torch.autograd.grad(out, inputs, torch.ones_like(out))
        with torch.no_grad():
            short_conv1d(x, w, b, m_arg, d_arg)


def warm_dynamic_short_conv_kernels(
    device: torch.device,
    x_dtype: torch.dtype,
    sw_dtype: torch.dtype,
    dyn_dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    kernel_size: int,
    *,
    train_static: bool,
) -> None:
    """Pre-compile forward and backward dynamic short-convolution kernels."""
    hidden = num_heads * head_dim
    x = torch.zeros((1, 4, hidden), device=device, dtype=x_dtype, requires_grad=True)
    sw = torch.zeros((kernel_size, hidden), device=device, dtype=sw_dtype, requires_grad=train_static)
    dyn = torch.zeros((1, 4, num_heads, kernel_size), device=device, dtype=dyn_dtype, requires_grad=True)
    mask = torch.ones((1, 4), device=device, dtype=torch.uint8)
    doc = torch.arange(4, device=device, dtype=torch.int32)
    inputs = (x, sw, dyn) if train_static else (x, dyn)
    for m_arg, d_arg in ((None, None), (mask, None), (None, doc)):
        out = dynamic_short_conv1d(x, sw, dyn, m_arg, d_arg, num_heads)
        torch.autograd.grad(out, inputs, torch.ones_like(out))
        with torch.no_grad():
            dynamic_short_conv1d(x, sw, dyn, m_arg, d_arg, num_heads)


def warm_sink_scale_transpose_kernel(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    head_dim: int,
) -> None:
    """Pre-compile forward and backward sink-scale + transpose kernels for contiguous and transposed sink layouts."""
    out = torch.zeros((1, heads, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
    lse = torch.zeros((1, heads, 4), device=device, dtype=torch.float32, requires_grad=True)
    for sinks in (
        torch.zeros((1, 4, heads), device=device, dtype=dtype, requires_grad=True).transpose(1, 2).unsqueeze(-1),
        torch.zeros((1, heads, 4, 1), device=device, dtype=dtype, requires_grad=True),
    ):
        y = sink_scale_transpose(out, lse, sinks, 4)
        torch.autograd.grad(y, (out, lse, sinks), torch.ones_like(y))
        with torch.no_grad():
            sink_scale_transpose(out, lse, sinks, 4)
