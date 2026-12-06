"""Triton kernels for Inkling 2 and Inkling-2-Mini attention projections, L2-clipping norms, log-position scaling,
unweighted per-head RMS normalization, sigmoid output gating, and post-linear top-k sigmoid router selection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_ELEM_BLOCK = 1024
_MAX_HEAD_DIM = 1024
_MAX_ROUTER_EXPERTS = 512
_MAX_ROUTER_TOPK = 16


def _head_block(dim: int) -> int:
    return max(16, triton.next_power_of_2(dim))


def _head_warps(block_d: int) -> int:
    if block_d <= 128:
        return 2
    if block_d <= 256:
        return 4
    return 8


@triton.jit(do_not_specialize=["n_elems"])
def _sigmoid_gate_fwd_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(out_ptr + offs, a * sig, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _sigmoid_gate_bwd_kernel(
    dy_ptr,
    a_ptr,
    g_ptr,
    da_ptr,
    dg_ptr,
    n_elems,
    CALC_DA: tl.constexpr,
    CALC_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    if CALC_DA:
        tl.store(da_ptr + offs, dy * sig, mask=mask)
    if CALC_DG:
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, dy * a * sig * (1.0 - sig), mask=mask)


class _SigmoidGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
        orig_shape = attn_output.shape
        a_c = attn_output.contiguous()
        g_c = gate_raw.contiguous()
        n_elems = a_c.numel()
        out = torch.empty_like(a_c)
        if n_elems > 0:
            grid = (triton.cdiv(n_elems, _ELEM_BLOCK),)
            _sigmoid_gate_fwd_kernel[grid](a_c, g_c, out, n_elems, BLOCK=_ELEM_BLOCK, num_warps=4)
        need_da, need_dg = ctx.needs_input_grad
        ctx.orig_shape = orig_shape
        ctx.n_elems = n_elems
        ctx.a_dtype = attn_output.dtype
        ctx.g_dtype = gate_raw.dtype
        ctx.saved_a = bool(need_dg)
        if need_da or need_dg:
            ctx.save_for_backward(*( (a_c, g_c) if need_dg else (g_c,) ))
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_da, need_dg = ctx.needs_input_grad
        if not (need_da or need_dg):
            return None, None
        n_elems = ctx.n_elems
        if n_elems == 0:
            da = grad_out.new_zeros(ctx.orig_shape, dtype=ctx.a_dtype) if need_da else None
            dg = grad_out.new_zeros(ctx.orig_shape, dtype=ctx.g_dtype) if need_dg else None
            return da, dg
        if ctx.saved_a:
            a_c, g_c = ctx.saved_tensors
        else:
            (g_c,) = ctx.saved_tensors
            a_c = g_c
        dy_c = grad_out.contiguous()
        da = torch.empty(n_elems, device=dy_c.device, dtype=ctx.a_dtype) if need_da else dy_c
        dg = torch.empty(n_elems, device=dy_c.device, dtype=ctx.g_dtype) if need_dg else dy_c
        grid = (triton.cdiv(n_elems, _ELEM_BLOCK),)
        _sigmoid_gate_bwd_kernel[grid](
            dy_c,
            a_c,
            g_c,
            da,
            dg,
            n_elems,
            CALC_DA=bool(need_da),
            CALC_DG=bool(need_dg),
            BLOCK=_ELEM_BLOCK,
            num_warps=4,
        )
        return (
            da.view(ctx.orig_shape) if need_da else None,
            dg.view(ctx.orig_shape) if need_dg else None,
        )


def inkling2_sigmoid_gate(attn_output: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
    """Compute ``(attn_output.float() * sigmoid(gate_raw.float())).to(attn_output.dtype)`` on CUDA."""
    return _SigmoidGateFn.apply(attn_output, gate_raw)


@triton.jit(do_not_specialize=["seq_len", "pos_b_stride"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_b_stride,
    threshold,
    log_alpha,
    inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    TRANSPOSE_BH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % num_heads
    bs = pid // num_heads
    s_idx = bs % seq_len
    b_idx = bs // seq_len
    cols = tl.arange(0, BLOCK_D)
    in_d = cols < head_dim

    x = tl.load(x_ptr + pid * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
        u = x * sc
    else:
        u = x
    r = tl.sqrt(tl.sum(u * u, axis=0))
    c = tl.minimum(1.0, threshold / (r + 1e-6))
    y = u * c
    if HAS_LOG_SCALE:
        y_round = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        pos = tl.load(pos_ptr + b_idx * pos_b_stride + s_idx).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        y = y_round * tau

    out_row = (b_idx * num_heads + h) * seq_len + s_idx if TRANSPOSE_BH else pid
    tl.store(out_ptr + out_row * head_dim + cols, y, mask=in_d)


@triton.jit(do_not_specialize=["seq_len", "pos_b_stride", "dy_sb", "dy_ss", "dy_sh", "dy_sd"])
def _l2_clip_bwd_kernel(
    dy_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    dx_ptr,
    dscale_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_b_stride,
    dy_sb,
    dy_ss,
    dy_sh,
    dy_sd,
    threshold,
    log_alpha,
    inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    CALC_DX: tl.constexpr,
    CALC_DSCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % num_heads
    bs = pid // num_heads
    s_idx = bs % seq_len
    b_idx = bs // seq_len
    cols = tl.arange(0, BLOCK_D)
    in_d = cols < head_dim

    dy_offs = b_idx * dy_sb + s_idx * dy_ss + h * dy_sh + cols * dy_sd
    dy = tl.load(dy_ptr + dy_offs, mask=in_d, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b_idx * pos_b_stride + s_idx).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        dz = (dy * tau).to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        dz = dy

    x = tl.load(x_ptr + pid * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
        u = x * sc
    else:
        sc = 1.0
        u = x

    r = tl.sqrt(tl.sum(u * u, axis=0))
    denom = r + 1e-6
    q = threshold / denom
    c = tl.minimum(1.0, q)
    dot = tl.sum(u * dz, axis=0)
    clipped = (q < 1.0) & (r > 0.0)
    safe_r_denom = tl.where(clipped, r * denom, 1.0)
    du = tl.where(clipped, c * (dz - (dot / safe_r_denom) * u), c * dz)

    if CALC_DX:
        dx = du * sc if HAS_SCALE else du
        tl.store(dx_ptr + pid * head_dim + cols, dx, mask=in_d)
    if HAS_SCALE and CALC_DSCALE:
        tl.atomic_add(dscale_ptr + h * head_dim + cols, du * x, mask=in_d)


class _L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
        transpose_bh: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        head_dim = orig_shape[-1]
        has_scale = scale is not None
        has_log = position_ids is not None
        x_c = x.contiguous()
        scale_c = scale.contiguous() if has_scale else None
        pos_c = position_ids.contiguous() if has_log else None

        if transpose_bh or has_log:
            batch_size, seq_len, num_heads, _ = orig_shape
        elif has_scale:
            num_heads = orig_shape[-2]
            batch_size = x_c.numel() // (num_heads * head_dim) if num_heads * head_dim > 0 else 0
            seq_len = 1
        else:
            batch_size = x_c.numel() // head_dim if head_dim > 0 else 0
            seq_len = 1
            num_heads = 1

        out_shape = (batch_size, num_heads, seq_len, head_dim) if transpose_bh else orig_shape
        n_vecs = batch_size * seq_len * num_heads
        out = x_c.new_empty(out_shape)
        pos_b_stride = seq_len if (has_log and pos_c.shape[0] > 1) else 0
        inv_n_floor = 1.0 / float(log_n_floor)

        if n_vecs > 0 and head_dim > 0:
            block_d = _head_block(head_dim)
            _l2_clip_fwd_kernel[(n_vecs,)](
                x_c,
                scale_c if has_scale else x_c,
                pos_c if has_log else x_c,
                out,
                seq_len,
                num_heads,
                head_dim,
                pos_b_stride,
                float(threshold),
                float(log_alpha),
                inv_n_floor,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log,
                TRANSPOSE_BH=transpose_bh,
                BLOCK_D=block_d,
                num_warps=_head_warps(block_d),
            )

        need_dx = ctx.needs_input_grad[0]
        need_dscale = bool(has_scale and ctx.needs_input_grad[1])
        ctx.orig_shape = orig_shape
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.n_vecs = n_vecs
        ctx.has_scale = has_scale
        ctx.has_log = has_log
        ctx.transpose_bh = transpose_bh
        ctx.pos_b_stride = pos_b_stride
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.inv_n_floor = inv_n_floor
        ctx.x_dtype = x.dtype
        ctx.scale_dtype = scale.dtype if has_scale else None
        ctx.scale_shape = scale.shape if has_scale else None
        if need_dx or need_dscale:
            saved: list[torch.Tensor] = [x_c]
            if has_scale:
                saved.append(scale_c)
            if has_log:
                saved.append(pos_c)
            ctx.save_for_backward(*saved)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[1])
        if not (need_dx or need_dscale):
            return None, None, None, None, None, None, None
        if ctx.n_vecs == 0 or ctx.head_dim == 0:
            dx = grad_out.new_zeros(ctx.orig_shape, dtype=ctx.x_dtype) if need_dx else None
            dscale = grad_out.new_zeros(ctx.scale_shape, dtype=ctx.scale_dtype) if need_dscale else None
            return dx, dscale, None, None, None, None, None

        saved = list(ctx.saved_tensors)
        x_c = saved[0]
        idx = 1
        scale_c = saved[idx] if ctx.has_scale else x_c
        if ctx.has_scale:
            idx += 1
        pos_c = saved[idx] if ctx.has_log else x_c

        if ctx.transpose_bh:
            dy_view = grad_out
            dy_sb, dy_sh, dy_ss, dy_sd = dy_view.stride()
        elif ctx.has_log:
            dy_view = grad_out
            dy_sb, dy_ss, dy_sh, dy_sd = dy_view.stride()
        else:
            dy_c = grad_out.contiguous().view(ctx.batch_size, ctx.seq_len, ctx.num_heads, ctx.head_dim)
            dy_view = dy_c
            dy_sb, dy_ss, dy_sh, dy_sd = dy_view.stride()

        dx = torch.empty_like(x_c) if need_dx else x_c
        dscale_fp32 = (
            torch.zeros((ctx.num_heads, ctx.head_dim), device=x_c.device, dtype=torch.float32) if need_dscale else x_c
        )
        block_d = _head_block(ctx.head_dim)
        _l2_clip_bwd_kernel[(ctx.n_vecs,)](
            dy_view,
            x_c,
            scale_c,
            pos_c,
            dx,
            dscale_fp32,
            ctx.seq_len,
            ctx.num_heads,
            ctx.head_dim,
            ctx.pos_b_stride,
            dy_sb,
            dy_ss,
            dy_sh,
            dy_sd,
            ctx.threshold,
            ctx.log_alpha,
            ctx.inv_n_floor,
            HAS_SCALE=ctx.has_scale,
            HAS_LOG_SCALE=ctx.has_log,
            CALC_DX=bool(need_dx),
            CALC_DSCALE=bool(need_dscale),
            BLOCK_D=block_d,
            num_warps=_head_warps(block_d),
        )
        return (
            dx.view(ctx.orig_shape) if need_dx else None,
            dscale_fp32.to(ctx.scale_dtype) if need_dscale else None,
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
    *,
    transpose_bh: bool = False,
) -> torch.Tensor:
    """Fused L2Clip / ScaledL2Clip / LogScaledL2Clip on CUDA, optionally writing contiguous ``[B, H, S, D]``."""
    return _L2ClipFn.apply(x, scale, position_ids, threshold, log_alpha, log_n_floor, transpose_bh)


@triton.jit(do_not_specialize=["seq_len", "pos_b_stride"])
def _log_scale_kernel(
    x_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    inner_dim,
    pos_b_stride,
    log_alpha,
    inv_n_floor,
    BLOCK_C: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    s_idx = bs % seq_len
    b_idx = bs // seq_len
    cols = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < inner_dim
    pos = tl.load(pos_ptr + b_idx * pos_b_stride + s_idx).to(tl.float32)
    tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) * inv_n_floor, 1.0))
    x = tl.load(x_ptr + bs * inner_dim + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + bs * inner_dim + cols, x * tau, mask=mask)


class _LogScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, position_ids: torch.Tensor, log_alpha: float, log_n_floor: float) -> torch.Tensor:
        orig_shape = x.shape
        batch_size, seq_len = orig_shape[0], orig_shape[1]
        inner_dim = orig_shape[2] * orig_shape[3]
        x_c = x.contiguous()
        pos_c = position_ids.contiguous()
        out = torch.empty_like(x_c)
        n_bs = batch_size * seq_len
        pos_b_stride = seq_len if pos_c.shape[0] > 1 else 0
        inv_n_floor = 1.0 / float(log_n_floor)
        if n_bs > 0 and inner_dim > 0:
            block_c = min(_ELEM_BLOCK, _head_block(inner_dim))
            grid = (n_bs, triton.cdiv(inner_dim, block_c))
            _log_scale_kernel[grid](
                x_c, pos_c, out, seq_len, inner_dim, pos_b_stride, float(log_alpha), inv_n_floor, BLOCK_C=block_c
            )
        ctx.orig_shape = orig_shape
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        ctx.inner_dim = inner_dim
        ctx.pos_b_stride = pos_b_stride
        ctx.log_alpha = float(log_alpha)
        ctx.inv_n_floor = inv_n_floor
        ctx.x_dtype = x.dtype
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(pos_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        n_bs = ctx.batch_size * ctx.seq_len
        if n_bs == 0 or ctx.inner_dim == 0:
            return grad_out.new_zeros(ctx.orig_shape, dtype=ctx.x_dtype), None, None, None
        (pos_c,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(dy_c, dtype=ctx.x_dtype)
        block_c = min(_ELEM_BLOCK, _head_block(ctx.inner_dim))
        grid = (n_bs, triton.cdiv(ctx.inner_dim, block_c))
        _log_scale_kernel[grid](
            dy_c,
            pos_c,
            dx,
            ctx.seq_len,
            ctx.inner_dim,
            ctx.pos_b_stride,
            ctx.log_alpha,
            ctx.inv_n_floor,
            BLOCK_C=block_c,
        )
        return dx.view(ctx.orig_shape), None, None, None


def inkling2_log_scale(
    x: torch.Tensor, position_ids: torch.Tensor, log_alpha: float, log_n_floor: float
) -> torch.Tensor:
    """Fused ``Inkling2[Loop]LogScale`` over ``[B, S, H, D]`` on CUDA."""
    return _LogScaleFn.apply(x, position_ids, log_alpha, log_n_floor)


@triton.jit(do_not_specialize=["seq_len"])
def _unweighted_rms_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_rms_ptr,
    seq_len,
    num_heads,
    head_dim,
    eps,
    SAVE_INV_RMS: tl.constexpr,
    TRANSPOSE_BH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    in_d = cols < head_dim
    x = tl.load(x_ptr + pid * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / head_dim + eps)
    if SAVE_INV_RMS:
        tl.store(inv_rms_ptr + pid, inv_rms)
    if TRANSPOSE_BH:
        h = pid % num_heads
        bs = pid // num_heads
        s_idx = bs % seq_len
        b_idx = bs // seq_len
        out_row = (b_idx * num_heads + h) * seq_len + s_idx
    else:
        out_row = pid
    tl.store(out_ptr + out_row * head_dim + cols, x * inv_rms, mask=in_d)


@triton.jit(do_not_specialize=["seq_len", "dy_sb", "dy_ss", "dy_sh", "dy_sd"])
def _unweighted_rms_bwd_kernel(
    dy_ptr,
    x_ptr,
    inv_rms_ptr,
    dx_ptr,
    seq_len,
    num_heads,
    head_dim,
    dy_sb,
    dy_ss,
    dy_sh,
    dy_sd,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h = pid % num_heads
    bs = pid // num_heads
    s_idx = bs % seq_len
    b_idx = bs // seq_len
    cols = tl.arange(0, BLOCK_D)
    in_d = cols < head_dim

    dy_offs = b_idx * dy_sb + s_idx * dy_ss + h * dy_sh + cols * dy_sd
    dy = tl.load(dy_ptr + dy_offs, mask=in_d, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + pid * head_dim + cols, mask=in_d, other=0.0).to(tl.float32)
    inv_rms = tl.load(inv_rms_ptr + pid)
    dot = tl.sum(x * dy, axis=0)
    scale = (inv_rms * inv_rms) * (dot / head_dim)
    dx = inv_rms * (dy - scale * x)
    tl.store(dx_ptr + pid * head_dim + cols, dx, mask=in_d)


class _UnweightedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, transpose_bh: bool) -> torch.Tensor:
        orig_shape = x.shape
        head_dim = orig_shape[-1]
        x_c = x.contiguous()
        if transpose_bh:
            batch_size, seq_len, num_heads, _ = orig_shape
            out_shape = (batch_size, num_heads, seq_len, head_dim)
        else:
            batch_size = x_c.numel() // head_dim if head_dim > 0 else 0
            seq_len = 1
            num_heads = 1
            out_shape = orig_shape
        n_vecs = batch_size * seq_len * num_heads
        out = x_c.new_empty(out_shape)
        need_dx = ctx.needs_input_grad[0]
        inv_rms = torch.empty(n_vecs, device=x_c.device, dtype=torch.float32) if (need_dx and n_vecs > 0) else x_c
        if n_vecs > 0 and head_dim > 0:
            block_d = _head_block(head_dim)
            _unweighted_rms_fwd_kernel[(n_vecs,)](
                x_c,
                out,
                inv_rms,
                seq_len,
                num_heads,
                head_dim,
                float(eps),
                SAVE_INV_RMS=bool(need_dx),
                TRANSPOSE_BH=transpose_bh,
                BLOCK_D=block_d,
                num_warps=_head_warps(block_d),
            )
        ctx.orig_shape = orig_shape
        ctx.batch_size = batch_size
        ctx.seq_len = seq_len
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.n_vecs = n_vecs
        ctx.transpose_bh = transpose_bh
        ctx.x_dtype = x.dtype
        if need_dx and n_vecs > 0:
            ctx.save_for_backward(x_c, inv_rms)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if ctx.n_vecs == 0 or ctx.head_dim == 0:
            return grad_out.new_zeros(ctx.orig_shape, dtype=ctx.x_dtype), None, None
        x_c, inv_rms = ctx.saved_tensors
        if ctx.transpose_bh:
            dy_view = grad_out
            dy_sb, dy_sh, dy_ss, dy_sd = dy_view.stride()
        else:
            dy_view = grad_out.contiguous().view(ctx.batch_size, ctx.seq_len, ctx.num_heads, ctx.head_dim)
            dy_sb, dy_ss, dy_sh, dy_sd = dy_view.stride()
        dx = torch.empty_like(x_c)
        block_d = _head_block(ctx.head_dim)
        _unweighted_rms_bwd_kernel[(ctx.n_vecs,)](
            dy_view,
            x_c,
            inv_rms,
            dx,
            ctx.seq_len,
            ctx.num_heads,
            ctx.head_dim,
            dy_sb,
            dy_ss,
            dy_sh,
            dy_sd,
            BLOCK_D=block_d,
            num_warps=_head_warps(block_d),
        )
        return dx.view(ctx.orig_shape), None, None


def inkling2_unweighted_rms_norm(x: torch.Tensor, eps: float, *, transpose_bh: bool = False) -> torch.Tensor:
    """Fused ``Inkling2[Loop]UnweightedRMSNorm`` on CUDA, optionally writing contiguous ``[B, H, S, D]``."""
    return _UnweightedRMSNormFn.apply(x, eps, transpose_bh)


@triton.jit(do_not_specialize=["n_tokens"])
def _topk_router_post_fwd_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    indices_ptr,
    unbiased_ptr,
    n_tokens,
    num_experts,
    routed_scale,
    norm_eps,
    SAVE_UNBIASED: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_E)
    in_e = cols < num_experts
    logit = tl.load(logits_ptr + row * num_experts + cols, mask=in_e, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=in_e, other=0.0).to(tl.float32)
    score = tl.sigmoid(logit)
    sel = tl.where(in_e, score + bias, -float("inf"))

    k_lanes = tl.arange(0, BLOCK_K)
    in_k = k_lanes < TOP_K
    s_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
    idx_vec = tl.zeros((BLOCK_K,), dtype=tl.int64)

    for k in tl.static_range(TOP_K):
        idx = tl.argmax(sel, axis=0)
        picked = cols == idx
        s_k = tl.sum(tl.where(picked, score, 0.0), axis=0)
        s_vec = tl.where(k_lanes == k, s_k, s_vec)
        idx_vec = tl.where(k_lanes == k, idx.to(tl.int64), idx_vec)
        sel = tl.where(picked, -float("inf"), sel)

    denom = tl.sum(s_vec, axis=0) + norm_eps
    w_vec = (s_vec / denom) * routed_scale
    base_k = row * TOP_K + k_lanes
    tl.store(indices_ptr + base_k, idx_vec, mask=in_k)
    tl.store(weights_ptr + base_k, w_vec, mask=in_k)
    if SAVE_UNBIASED:
        tl.store(unbiased_ptr + base_k, s_vec, mask=in_k)


@triton.jit(do_not_specialize=["n_tokens"])
def _topk_router_post_bwd_kernel(
    dw_ptr,
    indices_ptr,
    unbiased_ptr,
    dlogits_ptr,
    n_tokens,
    num_experts,
    routed_scale,
    norm_eps,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_lanes = tl.arange(0, BLOCK_K)
    in_k = k_lanes < TOP_K
    base_k = row * TOP_K + k_lanes

    dw = tl.load(dw_ptr + base_k, mask=in_k, other=0.0).to(tl.float32)
    s_vec = tl.load(unbiased_ptr + base_k, mask=in_k, other=0.0).to(tl.float32)
    g_vec = dw * routed_scale
    denom = tl.sum(s_vec, axis=0) + norm_eps
    dot = tl.sum(g_vec * s_vec, axis=0) / denom
    ds_vec = tl.where(in_k, (g_vec - dot) / denom, 0.0)
    dl_vec = ds_vec * s_vec * (1.0 - s_vec)

    cols = tl.arange(0, BLOCK_E)
    in_e = cols < num_experts
    dl_e = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(indices_ptr + row * TOP_K + k)
        val_k = tl.sum(tl.where(k_lanes == k, dl_vec, 0.0), axis=0)
        dl_e = tl.where(cols == idx_k, val_k, dl_e)
    tl.store(dlogits_ptr + row * num_experts + cols, dl_e, mask=in_e)


def _router_warps(block_e: int) -> int:
    if block_e <= 128:
        return 1
    if block_e <= 256:
        return 2
    return 4


class _TopKRouterPostFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens, num_experts = logits.shape
        logits_c = logits.contiguous()
        bias_c = bias.contiguous()
        weights = torch.empty((n_tokens, top_k), device=logits_c.device, dtype=torch.float32)
        indices = torch.empty((n_tokens, top_k), device=logits_c.device, dtype=torch.long)
        need_dlogits = ctx.needs_input_grad[0]
        unbiased = (
            torch.empty((n_tokens, top_k), device=logits_c.device, dtype=torch.float32)
            if (need_dlogits and n_tokens > 0)
            else weights
        )
        if n_tokens > 0:
            block_e = max(16, triton.next_power_of_2(num_experts))
            block_k = max(2, triton.next_power_of_2(top_k))
            _topk_router_post_fwd_kernel[(n_tokens,)](
                logits_c,
                bias_c,
                weights,
                indices,
                unbiased,
                n_tokens,
                num_experts,
                float(routed_scaling_factor),
                float(norm_eps),
                SAVE_UNBIASED=bool(need_dlogits),
                TOP_K=top_k,
                BLOCK_K=block_k,
                BLOCK_E=block_e,
                num_warps=_router_warps(block_e),
            )
        ctx.mark_non_differentiable(indices)
        ctx.n_tokens = n_tokens
        ctx.num_experts = num_experts
        ctx.top_k = top_k
        ctx.routed_scale = float(routed_scaling_factor)
        ctx.norm_eps = float(norm_eps)
        ctx.logits_dtype = logits.dtype
        ctx.logits_shape = logits.shape
        if need_dlogits and n_tokens > 0:
            ctx.save_for_backward(indices, unbiased)
        return weights, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights: torch.Tensor | None, _grad_indices: torch.Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        if ctx.n_tokens == 0 or grad_weights is None:
            device = grad_weights.device if grad_weights is not None else "cuda"
            return torch.zeros(ctx.logits_shape, device=device, dtype=ctx.logits_dtype), None, None, None, None
        indices, unbiased = ctx.saved_tensors
        dw_c = grad_weights.contiguous()
        dlogits = torch.empty((ctx.n_tokens, ctx.num_experts), device=dw_c.device, dtype=torch.float32)
        block_e = max(16, triton.next_power_of_2(ctx.num_experts))
        block_k = max(2, triton.next_power_of_2(ctx.top_k))
        _topk_router_post_bwd_kernel[(ctx.n_tokens,)](
            dw_c,
            indices,
            unbiased,
            dlogits,
            ctx.n_tokens,
            ctx.num_experts,
            ctx.routed_scale,
            ctx.norm_eps,
            TOP_K=ctx.top_k,
            BLOCK_K=block_k,
            BLOCK_E=block_e,
            num_warps=_router_warps(block_e),
        )
        return dlogits.to(ctx.logits_dtype), None, None, None, None


def can_fuse_topk_router_post(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> bool:
    """Whether ``(logits, bias, top_k)`` meets the fused post-linear sigmoid router constraints."""
    return (
        logits.is_cuda
        and bias.is_cuda
        and logits.device == bias.device
        and logits.dim() == 2
        and bias.dim() == 1
        and logits.shape[1] == bias.shape[0]
        and logits.dtype == torch.float32
        and bias.dtype == torch.float32
        and not bias.requires_grad
        and 1 <= top_k <= _MAX_ROUTER_TOPK
        and top_k <= logits.shape[1] <= _MAX_ROUTER_EXPERTS
    )


def inkling2_topk_router_post(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sigmoid + bias + topk + unbiased gather + renorm`` returning ``(weights, indices)``."""
    return _TopKRouterPostFn.apply(logits, bias, top_k, routed_scaling_factor, norm_eps)


def can_fuse_head_dim(dim: int) -> bool:
    return 1 <= dim <= _MAX_HEAD_DIM


def warm_inkling2_r3_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    gate_dims: tuple[int, ...],
    clip_specs: tuple[tuple[int, int, bool, bool, bool, bool], ...],
    rms_specs: tuple[tuple[int, int, bool], ...],
    router_specs: tuple[tuple[int, int], ...],
) -> None:
    """Precompile R3 Triton forward and backward kernels for ``model``'s geometries."""
    for dim in gate_dims:
        a = torch.zeros((2, dim), device=device, dtype=dtype, requires_grad=True)
        for train_g in (False, True):
            g = torch.zeros((2, dim), device=device, dtype=dtype, requires_grad=train_g)
            y = inkling2_sigmoid_gate(a, g)
            torch.autograd.grad(y.sum(), (a, g) if train_g else (a,))

    pos = torch.zeros((1, 2), device=device, dtype=torch.long)
    for num_heads, head_dim, has_scale, has_log, transpose_bh, train_scale in clip_specs:
        if not can_fuse_head_dim(head_dim):
            continue
        x = torch.zeros((1, 2, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        sc = (
            torch.ones((num_heads, head_dim), device=device, dtype=dtype, requires_grad=train_scale)
            if has_scale
            else None
        )
        y = inkling2_l2_clip(
            x,
            sc,
            1.0,
            pos if has_log else None,
            0.1 if has_log else 0.0,
            1024.0,
            transpose_bh=transpose_bh,
        )
        inputs = (x, sc) if (sc is not None and train_scale) else (x,)
        torch.autograd.grad(y.sum(), inputs)

    for num_heads, head_dim, transpose_bh in rms_specs:
        if not can_fuse_head_dim(head_dim):
            continue
        x = torch.zeros((1, 2, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        y = inkling2_unweighted_rms_norm(x, 1e-6, transpose_bh=transpose_bh)
        torch.autograd.grad(y.sum(), (x,))

    for num_experts, top_k in router_specs:
        if not (1 <= top_k <= _MAX_ROUTER_TOPK and top_k <= num_experts <= _MAX_ROUTER_EXPERTS):
            continue
        logits = torch.zeros((2, num_experts), device=device, dtype=torch.float32, requires_grad=True)
        bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        w, _ = inkling2_topk_router_post(logits, bias, top_k, 2.5)
        torch.autograd.grad(w.sum(), (logits,))
