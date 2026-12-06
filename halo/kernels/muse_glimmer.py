"""Fused Triton kernels for Muse Glimmer: centered, sandwich-residual, and unweighted RMSNorms, contiguous Q/K head
RMSNorm with query scale and optional split-half RoPE, attention output sigmoid gating, and chunked bf16-softcapped
cross-entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

SUPPORTED_MUSE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
MAX_FUSED_NORM_DIM = 8192
DEFAULT_SOFTCAP_CE_CHUNK_ROWS = 4096

_BF16_CODE = 0
_FP16_CODE = 1
_FP32_CODE = 2


def uses_muse_glimmer_kernels() -> bool:
    """Read per call so tests and A/B checks toggle without reinstalling patches."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return _BF16_CODE
    if dtype == torch.float16:
        return _FP16_CODE
    if dtype == torch.float32:
        return _FP32_CODE
    raise ValueError(f"Unsupported Muse Glimmer kernel dtype: {dtype}")


@triton.jit
def _round_to_input_dtype(val, DTYPE_CODE: tl.constexpr):
    if DTYPE_CODE == 0:
        return val.to(tl.bfloat16).to(tl.float32)
    if DTYPE_CODE == 1:
        return val.to(tl.float16).to(tl.float32)
    return val


# ---------------------------------------------------------------------------
# 1. Centered (1 + w) and Unweighted / Weighted RMSNorm (fp32 normalize + cast)
# ---------------------------------------------------------------------------


def _rms_norm_num_warps(block_n: int) -> int:
    if block_n <= 256:
        return 2
    if block_n <= 1024:
        return 4
    if block_n <= 4096:
        return 8
    return 16


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x,
    n_rows,
    n_cols,
    eps,
    OFFSET: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    out = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = out * (OFFSET + w)
    tl.store(y_ptr + row * n_cols + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    stride_dy,
    stride_x,
    n_rows,
    n_cols,
    OFFSET: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    x_hat = x * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy_scaled = dy * (OFFSET + w)
    else:
        dy_scaled = dy
    c1 = tl.sum(dy_scaled * x_hat, axis=0) / n_cols
    dx = (dy_scaled - x_hat * c1) * rstd
    tl.store(dx_ptr + row * n_cols + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_dx_dw_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_partial_ptr,
    stride_dy,
    stride_x,
    n_rows,
    n_cols,
    n_programs,
    OFFSET: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = OFFSET + w
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    row = pid
    while row < n_rows:
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        dw_acc += dy * x_hat
        if COMPUTE_DX:
            dy_scaled = dy * scale
            c1 = tl.sum(dy_scaled * x_hat, axis=0) / n_cols
            dx = (dy_scaled - x_hat * c1) * rstd
            tl.store(dx_ptr + row * n_cols + cols, dx, mask=mask)
        row += n_programs
    tl.store(dw_partial_ptr + pid * n_cols + cols, dw_acc, mask=mask)


class _MuseRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols) if x.stride(-1) != 1 else x.reshape(-1, n_cols)
        n_rows = x_2d.shape[0]
        y = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
        has_weight = weight is not None
        need_grad = ctx.needs_input_grad[0] or (has_weight and ctx.needs_input_grad[1])
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32) if (need_grad and n_rows > 0) else x_2d
        if n_rows > 0:
            block_n = max(16, triton.next_power_of_2(n_cols))
            w_arg = weight if has_weight else x_2d
            _rms_norm_fwd_kernel[(n_rows,)](
                x_2d,
                w_arg,
                y,
                rstd,
                x_2d.stride(0),
                n_rows,
                n_cols,
                float(eps),
                OFFSET=float(offset),
                HAS_WEIGHT=has_weight,
                SAVE_RSTD=need_grad,
                BLOCK_N=block_n,
                num_warps=_rms_norm_num_warps(block_n),
            )
        if need_grad:
            if has_weight:
                ctx.save_for_backward(x_2d, rstd, weight)
            else:
                ctx.save_for_backward(x_2d, rstd)
        ctx.has_weight = has_weight
        ctx.offset = float(offset)
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.n_cols = n_cols
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        n_rows, n_cols = ctx.n_rows, ctx.n_cols
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.has_weight and ctx.needs_input_grad[1]
        if n_rows == 0:
            if ctx.has_weight:
                x_2d, _, weight = ctx.saved_tensors
                dw = torch.zeros_like(weight) if need_dw else None
            else:
                x_2d, _ = ctx.saved_tensors
                dw = None
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            return dx, dw, None, None

        if ctx.has_weight:
            x_2d, rstd, weight = ctx.saved_tensors
        else:
            x_2d, rstd = ctx.saved_tensors
            weight = None

        dy_2d = (
            grad_out.contiguous().view(n_rows, n_cols)
            if grad_out.stride(-1) != 1
            else grad_out.reshape(n_rows, n_cols)
        )
        block_n = max(16, triton.next_power_of_2(n_cols))
        warps = _rms_norm_num_warps(block_n)
        dx_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if need_dx else dy_2d

        if need_dw:
            assert weight is not None
            n_programs = min(n_rows, 256)
            dw_partial = torch.empty((n_programs, n_cols), device=x_2d.device, dtype=torch.float32)
            _rms_norm_bwd_dx_dw_kernel[(n_programs,)](
                dy_2d,
                x_2d,
                weight,
                rstd,
                dx_2d,
                dw_partial,
                dy_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                n_programs,
                OFFSET=ctx.offset,
                COMPUTE_DX=need_dx,
                BLOCK_N=block_n,
                num_warps=warps,
            )
            dw = dw_partial.sum(dim=0).to(weight.dtype)
        else:
            dw = None
            if need_dx:
                w_arg = weight if ctx.has_weight else x_2d
                _rms_norm_bwd_dx_kernel[(n_rows,)](
                    dy_2d,
                    x_2d,
                    w_arg,
                    rstd,
                    dx_2d,
                    dy_2d.stride(0),
                    x_2d.stride(0),
                    n_rows,
                    n_cols,
                    OFFSET=ctx.offset,
                    HAS_WEIGHT=ctx.has_weight,
                    BLOCK_N=block_n,
                    num_warps=warps,
                )

        dx = dx_2d.view(ctx.orig_shape) if need_dx else None
        return dx, dw, None, None


def muse_rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, offset: float = 0.0
) -> torch.Tensor:
    """Fused fp32 RMSNorm with optional ``(offset + weight)`` scaling in fp32 before casting back to ``x.dtype``."""
    return _MuseRMSNormFn.apply(x, weight, eps, offset)


# ---------------------------------------------------------------------------
# 1b. Fused Sandwich Centered RMSNorm + Residual Add (+ Next Pre-Norm)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps_post"])
def _post_norm_add_fwd_kernel(
    r_ptr,
    x_ptr,
    w_post_ptr,
    out_ptr,
    rstd_ptr,
    stride_r,
    stride_x,
    n_rows,
    n_cols,
    eps_post,
    SAVE_RSTD: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps_post)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    post = _round_to_input_dtype(x * rstd * (1.0 + w_post), DTYPE_CODE)
    tl.store(out_ptr + row * n_cols + cols, r + post, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "eps_post", "eps_pre"])
def _post_norm_add_pre_norm_fwd_kernel(
    r_ptr,
    x_ptr,
    w_post_ptr,
    w_pre_ptr,
    h_out_ptr,
    y_out_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    stride_r,
    stride_x,
    n_rows,
    n_cols,
    eps_post,
    eps_pre,
    SAVE_RSTD: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps_post)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    post = _round_to_input_dtype(x * rstd_post * (1.0 + w_post), DTYPE_CODE)
    h = _round_to_input_dtype(r + post, DTYPE_CODE)
    tl.store(h_out_ptr + row * n_cols + cols, h, mask=mask)

    rstd_pre = tl.rsqrt(tl.sum(h * h, axis=0) / n_cols + eps_pre)
    if SAVE_RSTD:
        tl.store(rstd_post_ptr + row, rstd_post)
        tl.store(rstd_pre_ptr + row, rstd_pre)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = h * rstd_pre * (1.0 + w_pre)
    tl.store(y_out_ptr + row * n_cols + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_add_pre_norm_bwd_kernel(
    dh_ptr,
    dy_ptr,
    x_ptr,
    h_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dr_ptr,
    dx_ptr,
    stride_dh,
    stride_dy,
    stride_x,
    n_rows,
    n_cols,
    NEED_DR: tl.constexpr,
    NEED_DX: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    dh_ext = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_pre = tl.load(rstd_pre_ptr + row).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h_hat = h * rstd_pre
    dy_scaled = dy * (1.0 + w_pre)
    c_pre = tl.sum(dy_scaled * h_hat, axis=0) / n_cols
    dh_from_pre = _round_to_input_dtype((dy_scaled - h_hat * c_pre) * rstd_pre, DTYPE_CODE)
    dh_total = _round_to_input_dtype(dh_ext + dh_from_pre, DTYPE_CODE)

    if NEED_DR:
        tl.store(dr_ptr + row * n_cols + cols, dh_total, mask=mask)
    if NEED_DX:
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)
        w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x * rstd_post
        dh_scaled = dh_total * (1.0 + w_post)
        c_post = tl.sum(dh_scaled * x_hat, axis=0) / n_cols
        dx = (dh_scaled - x_hat * c_post) * rstd_post
        tl.store(dx_ptr + row * n_cols + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_add_pre_norm_bwd_dw_kernel(
    dh_ptr,
    dy_ptr,
    x_ptr,
    h_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dr_ptr,
    dx_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    stride_dh,
    stride_dy,
    stride_x,
    n_rows,
    n_cols,
    n_programs,
    NEED_DR: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW_POST: tl.constexpr,
    NEED_DW_PRE: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    scale_post = 1.0 + tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_pre = 1.0 + tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_post_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    dw_pre_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    row = pid
    while row < n_rows:
        dh_ext = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_pre = tl.load(rstd_pre_ptr + row).to(tl.float32)
        h_hat = h * rstd_pre
        if NEED_DW_PRE:
            dw_pre_acc += dy * h_hat
        dy_scaled = dy * scale_pre
        c_pre = tl.sum(dy_scaled * h_hat, axis=0) / n_cols
        dh_from_pre = _round_to_input_dtype((dy_scaled - h_hat * c_pre) * rstd_pre, DTYPE_CODE)
        dh_total = _round_to_input_dtype(dh_ext + dh_from_pre, DTYPE_CODE)
        if NEED_DR:
            tl.store(dr_ptr + row * n_cols + cols, dh_total, mask=mask)
        if NEED_DX or NEED_DW_POST:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)
            x_hat = x * rstd_post
            if NEED_DW_POST:
                dw_post_acc += dh_total * x_hat
            if NEED_DX:
                dh_scaled = dh_total * scale_post
                c_post = tl.sum(dh_scaled * x_hat, axis=0) / n_cols
                dx = (dh_scaled - x_hat * c_post) * rstd_post
                tl.store(dx_ptr + row * n_cols + cols, dx, mask=mask)
        row += n_programs
    if NEED_DW_POST:
        tl.store(dw_post_partial_ptr + pid * n_cols + cols, dw_post_acc, mask=mask)
    if NEED_DW_PRE:
        tl.store(dw_pre_partial_ptr + pid * n_cols + cols, dw_pre_acc, mask=mask)


class _MusePostNormAddFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, x: torch.Tensor, w_post: torch.Tensor, eps_post: float) -> torch.Tensor:
        orig_shape = residual.shape
        n_cols = orig_shape[-1]
        r_2d = residual.contiguous().view(-1, n_cols) if residual.stride(-1) != 1 else residual.reshape(-1, n_cols)
        x_2d = x.contiguous().view(-1, n_cols) if x.stride(-1) != 1 else x.reshape(-1, n_cols)
        n_rows = r_2d.shape[0]
        out = torch.empty((n_rows, n_cols), device=residual.device, dtype=residual.dtype)
        need_x_bwd = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        rstd = torch.empty((n_rows,), device=residual.device, dtype=torch.float32) if (need_x_bwd and n_rows > 0) else x_2d
        if n_rows > 0:
            block_n = max(16, triton.next_power_of_2(n_cols))
            _post_norm_add_fwd_kernel[(n_rows,)](
                r_2d,
                x_2d,
                w_post,
                out,
                rstd,
                r_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                float(eps_post),
                SAVE_RSTD=need_x_bwd,
                DTYPE_CODE=_dtype_code(x.dtype),
                BLOCK_N=block_n,
                num_warps=_rms_norm_num_warps(block_n),
            )
        if need_x_bwd:
            ctx.save_for_backward(x_2d, rstd, w_post)
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.n_cols = n_cols
        ctx.dtype = residual.dtype
        ctx.device = residual.device
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dr = ctx.needs_input_grad[0]
        need_dx = ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        dr = grad_out if need_dr else None
        n_rows, n_cols = ctx.n_rows, ctx.n_cols
        if not need_dx and not need_dw:
            return dr, None, None, None
        if n_rows == 0:
            x_2d, _, w_post = ctx.saved_tensors
            dx = torch.zeros(ctx.orig_shape, device=ctx.device, dtype=ctx.dtype) if need_dx else None
            dw = torch.zeros_like(w_post) if need_dw else None
            return dr, dx, dw, None

        x_2d, rstd, w_post = ctx.saved_tensors
        dy_2d = (
            grad_out.contiguous().view(n_rows, n_cols)
            if grad_out.stride(-1) != 1
            else grad_out.reshape(n_rows, n_cols)
        )
        block_n = max(16, triton.next_power_of_2(n_cols))
        warps = _rms_norm_num_warps(block_n)
        dx_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if need_dx else dy_2d
        if need_dw:
            n_programs = min(n_rows, 256)
            dw_partial = torch.empty((n_programs, n_cols), device=x_2d.device, dtype=torch.float32)
            _rms_norm_bwd_dx_dw_kernel[(n_programs,)](
                dy_2d,
                x_2d,
                w_post,
                rstd,
                dx_2d,
                dw_partial,
                dy_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                n_programs,
                OFFSET=1.0,
                COMPUTE_DX=need_dx,
                BLOCK_N=block_n,
                num_warps=warps,
            )
            dw = dw_partial.sum(dim=0).to(w_post.dtype)
        else:
            dw = None
            _rms_norm_bwd_dx_kernel[(n_rows,)](
                dy_2d,
                x_2d,
                w_post,
                rstd,
                dx_2d,
                dy_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                OFFSET=1.0,
                HAS_WEIGHT=True,
                BLOCK_N=block_n,
                num_warps=warps,
            )
        return dr, (dx_2d.view(ctx.orig_shape) if need_dx else None), dw, None


class _MusePostNormAddPreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        x: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps_post: float,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        n_cols = orig_shape[-1]
        r_2d = residual.contiguous().view(-1, n_cols) if residual.stride(-1) != 1 else residual.reshape(-1, n_cols)
        x_2d = x.contiguous().view(-1, n_cols) if x.stride(-1) != 1 else x.reshape(-1, n_cols)
        n_rows = r_2d.shape[0]
        h_out = torch.empty((n_rows, n_cols), device=residual.device, dtype=residual.dtype)
        y_out = torch.empty((n_rows, n_cols), device=residual.device, dtype=residual.dtype)
        need_grad = any(ctx.needs_input_grad[:4])
        if need_grad and n_rows > 0:
            rstd_post = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
            rstd_pre = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
        else:
            rstd_post = rstd_pre = x_2d
        dtype_code = _dtype_code(x.dtype)
        if n_rows > 0:
            block_n = max(16, triton.next_power_of_2(n_cols))
            _post_norm_add_pre_norm_fwd_kernel[(n_rows,)](
                r_2d,
                x_2d,
                w_post,
                w_pre,
                h_out,
                y_out,
                rstd_post,
                rstd_pre,
                r_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                float(eps_post),
                float(eps_pre),
                SAVE_RSTD=need_grad,
                DTYPE_CODE=dtype_code,
                BLOCK_N=block_n,
                num_warps=_rms_norm_num_warps(block_n),
            )
        if need_grad:
            ctx.save_for_backward(x_2d, h_out, rstd_post, rstd_pre, w_post, w_pre)
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.n_cols = n_cols
        ctx.dtype_code = dtype_code
        return h_out.view(orig_shape), y_out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor, grad_y: torch.Tensor):
        need_dr, need_dx, need_dw_post, need_dw_pre = ctx.needs_input_grad[:4]
        if not (need_dr or need_dx or need_dw_post or need_dw_pre):
            return None, None, None, None, None, None
        n_rows, n_cols = ctx.n_rows, ctx.n_cols
        x_2d, h_2d, rstd_post, rstd_pre, w_post, w_pre = ctx.saved_tensors
        if n_rows == 0:
            dr = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dr else None
            dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            dw_post = torch.zeros_like(w_post) if need_dw_post else None
            dw_pre = torch.zeros_like(w_pre) if need_dw_pre else None
            return dr, dx, dw_post, dw_pre, None, None

        dh_2d = grad_h.contiguous().view(n_rows, n_cols) if grad_h.stride(-1) != 1 else grad_h.reshape(n_rows, n_cols)
        dy_2d = grad_y.contiguous().view(n_rows, n_cols) if grad_y.stride(-1) != 1 else grad_y.reshape(n_rows, n_cols)
        dr_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if need_dr else dh_2d
        dx_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if need_dx else dy_2d
        block_n = max(16, triton.next_power_of_2(n_cols))
        warps = _rms_norm_num_warps(block_n)

        if need_dw_post or need_dw_pre:
            n_programs = min(n_rows, 256)
            dw_post_p = (
                torch.empty((n_programs, n_cols), device=x_2d.device, dtype=torch.float32) if need_dw_post else rstd_post
            )
            dw_pre_p = (
                torch.empty((n_programs, n_cols), device=x_2d.device, dtype=torch.float32) if need_dw_pre else rstd_pre
            )
            _post_norm_add_pre_norm_bwd_dw_kernel[(n_programs,)](
                dh_2d,
                dy_2d,
                x_2d,
                h_2d,
                w_post,
                w_pre,
                rstd_post,
                rstd_pre,
                dr_2d,
                dx_2d,
                dw_post_p,
                dw_pre_p,
                dh_2d.stride(0),
                dy_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                n_programs,
                NEED_DR=need_dr,
                NEED_DX=need_dx,
                NEED_DW_POST=need_dw_post,
                NEED_DW_PRE=need_dw_pre,
                DTYPE_CODE=ctx.dtype_code,
                BLOCK_N=block_n,
                num_warps=warps,
            )
            dw_post = dw_post_p.sum(dim=0).to(w_post.dtype) if need_dw_post else None
            dw_pre = dw_pre_p.sum(dim=0).to(w_pre.dtype) if need_dw_pre else None
        else:
            dw_post = dw_pre = None
            _post_norm_add_pre_norm_bwd_kernel[(n_rows,)](
                dh_2d,
                dy_2d,
                x_2d,
                h_2d,
                w_post,
                w_pre,
                rstd_post,
                rstd_pre,
                dr_2d,
                dx_2d,
                dh_2d.stride(0),
                dy_2d.stride(0),
                x_2d.stride(0),
                n_rows,
                n_cols,
                NEED_DR=need_dr,
                NEED_DX=need_dx,
                DTYPE_CODE=ctx.dtype_code,
                BLOCK_N=block_n,
                num_warps=warps,
            )
        return (
            dr_2d.view(ctx.orig_shape) if need_dr else None,
            dx_2d.view(ctx.orig_shape) if need_dx else None,
            dw_post,
            dw_pre,
            None,
            None,
        )


def muse_post_norm_add(residual: torch.Tensor, x: torch.Tensor, w_post: torch.Tensor, eps_post: float) -> torch.Tensor:
    """Fused ``residual + centered_rms_norm(x, w_post, eps_post)`` rounding ``post_norm(x)`` before ``+ residual``."""
    return _MusePostNormAddFn.apply(residual, x, w_post, eps_post)


def muse_post_norm_add_pre_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``h = residual + centered_rms_norm(x, w_post, eps_post)`` and ``y = centered_rms_norm(h, w_pre, eps_pre)``."""
    return _MusePostNormAddPreNormFn.apply(residual, x, w_post, w_pre, eps_post, eps_pre)


# ---------------------------------------------------------------------------
# 2. Contiguous [B, S, H, D] Unweighted Q/K RMSNorm + qk_scale + Optional RoPE
# ---------------------------------------------------------------------------

_QK_HEADS_PER_BLOCK = 4


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "stride_cos_b", "stride_cos_s", "eps", "qk_scale"])
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_ptr,
    n_tokens,
    seq_len,
    stride_cos_b,
    stride_cos_s,
    eps,
    qk_scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= n_tokens:
        return
    h_block = tl.program_id(1) * HEADS_PER_BLOCK
    total_heads = NUM_Q_HEADS + NUM_KV_HEADS
    cols0 = tl.arange(0, HALF_DIM)
    cols1 = HALF_DIM + cols0

    if HAS_ROPE:
        b_idx = token_idx // seq_len
        s_idx = token_idx - b_idx * seq_len
        cs_base = b_idx * stride_cos_b + s_idx * stride_cos_s
        c0 = tl.load(cos_ptr + cs_base + cols0).to(tl.float32)
        c1 = tl.load(cos_ptr + cs_base + cols1).to(tl.float32)
        s0 = tl.load(sin_ptr + cs_base + cols0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + cols1).to(tl.float32)

    for r in tl.static_range(HEADS_PER_BLOCK):
        h = h_block + r
        if h < NUM_Q_HEADS:
            offset = (token_idx * NUM_Q_HEADS + h) * HEAD_DIM
            x0 = tl.load(q_ptr + offset + cols0).to(tl.float32)
            x1 = tl.load(q_ptr + offset + cols1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HEAD_DIM
            rstd = tl.rsqrt(mean_sq + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + token_idx * total_heads + h, rstd)
            n0 = _round_to_input_dtype(x0 * rstd, DTYPE_CODE)
            n1 = _round_to_input_dtype(x1 * rstd, DTYPE_CODE)
            n0 = _round_to_input_dtype(n0 * qk_scale, DTYPE_CODE)
            n1 = _round_to_input_dtype(n1 * qk_scale, DTYPE_CODE)
            if HAS_ROPE:
                o0 = _round_to_input_dtype(n0 * c0, DTYPE_CODE) + _round_to_input_dtype((-n1) * s0, DTYPE_CODE)
                o1 = _round_to_input_dtype(n1 * c1, DTYPE_CODE) + _round_to_input_dtype(n0 * s1, DTYPE_CODE)
            else:
                o0, o1 = n0, n1
            tl.store(q_out_ptr + offset + cols0, o0)
            tl.store(q_out_ptr + offset + cols1, o1)
        elif h < total_heads:
            kh = h - NUM_Q_HEADS
            offset = (token_idx * NUM_KV_HEADS + kh) * HEAD_DIM
            x0 = tl.load(k_ptr + offset + cols0).to(tl.float32)
            x1 = tl.load(k_ptr + offset + cols1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HEAD_DIM
            rstd = tl.rsqrt(mean_sq + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + token_idx * total_heads + h, rstd)
            n0 = _round_to_input_dtype(x0 * rstd, DTYPE_CODE)
            n1 = _round_to_input_dtype(x1 * rstd, DTYPE_CODE)
            if HAS_ROPE:
                o0 = _round_to_input_dtype(n0 * c0, DTYPE_CODE) + _round_to_input_dtype((-n1) * s0, DTYPE_CODE)
                o1 = _round_to_input_dtype(n1 * c1, DTYPE_CODE) + _round_to_input_dtype(n0 * s1, DTYPE_CODE)
            else:
                o0, o1 = n0, n1
            tl.store(k_out_ptr + offset + cols0, o0)
            tl.store(k_out_ptr + offset + cols1, o1)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "stride_cos_b",
        "stride_cos_s",
        "stride_dq_b",
        "stride_dq_s",
        "stride_dq_h",
        "stride_dk_b",
        "stride_dk_s",
        "stride_dk_h",
        "qk_scale",
    ]
)
def _qk_norm_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dq_in_ptr,
    dk_in_ptr,
    n_tokens,
    seq_len,
    stride_cos_b,
    stride_cos_s,
    stride_dq_b,
    stride_dq_s,
    stride_dq_h,
    stride_dk_b,
    stride_dk_s,
    stride_dk_h,
    qk_scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    HEADS_PER_BLOCK: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    if token_idx >= n_tokens:
        return
    h_block = tl.program_id(1) * HEADS_PER_BLOCK
    total_heads = NUM_Q_HEADS + NUM_KV_HEADS
    b_idx = token_idx // seq_len
    s_idx = token_idx - b_idx * seq_len
    cols0 = tl.arange(0, HALF_DIM)
    cols1 = HALF_DIM + cols0

    if HAS_ROPE:
        cs_base = b_idx * stride_cos_b + s_idx * stride_cos_s
        c0 = tl.load(cos_ptr + cs_base + cols0).to(tl.float32)
        c1 = tl.load(cos_ptr + cs_base + cols1).to(tl.float32)
        s0 = tl.load(sin_ptr + cs_base + cols0).to(tl.float32)
        s1 = tl.load(sin_ptr + cs_base + cols1).to(tl.float32)

    for r in tl.static_range(HEADS_PER_BLOCK):
        h = h_block + r
        if h < NUM_Q_HEADS:
            if NEED_DQ:
                in_off = (token_idx * NUM_Q_HEADS + h) * HEAD_DIM
                dout_off = b_idx * stride_dq_b + s_idx * stride_dq_s + h * stride_dq_h
                x0 = tl.load(q_ptr + in_off + cols0).to(tl.float32)
                x1 = tl.load(q_ptr + in_off + cols1).to(tl.float32)
                do0 = tl.load(dq_out_ptr + dout_off + cols0).to(tl.float32)
                do1 = tl.load(dq_out_ptr + dout_off + cols1).to(tl.float32)
                rstd = tl.load(rstd_ptr + token_idx * total_heads + h).to(tl.float32)
                if HAS_ROPE:
                    dn0 = _round_to_input_dtype(
                        _round_to_input_dtype(do0 * c0, DTYPE_CODE) + _round_to_input_dtype(do1 * s1, DTYPE_CODE),
                        DTYPE_CODE,
                    )
                    dn1 = _round_to_input_dtype(
                        _round_to_input_dtype(do1 * c1, DTYPE_CODE) - _round_to_input_dtype(do0 * s0, DTYPE_CODE),
                        DTYPE_CODE,
                    )
                else:
                    dn0, dn1 = do0, do1
                dn0 = _round_to_input_dtype(dn0 * qk_scale, DTYPE_CODE)
                dn1 = _round_to_input_dtype(dn1 * qk_scale, DTYPE_CODE)
                xh0 = x0 * rstd
                xh1 = x1 * rstd
                dot = (tl.sum(dn0 * xh0, axis=0) + tl.sum(dn1 * xh1, axis=0)) / HEAD_DIM
                dx0 = (dn0 - xh0 * dot) * rstd
                dx1 = (dn1 - xh1 * dot) * rstd
                tl.store(dq_in_ptr + in_off + cols0, dx0)
                tl.store(dq_in_ptr + in_off + cols1, dx1)
        elif h >= NUM_Q_HEADS and h < total_heads and NEED_DK:
            kh = h - NUM_Q_HEADS
            in_off = (token_idx * NUM_KV_HEADS + kh) * HEAD_DIM
            dout_off = b_idx * stride_dk_b + s_idx * stride_dk_s + kh * stride_dk_h
            x0 = tl.load(k_ptr + in_off + cols0).to(tl.float32)
            x1 = tl.load(k_ptr + in_off + cols1).to(tl.float32)
            do0 = tl.load(dk_out_ptr + dout_off + cols0).to(tl.float32)
            do1 = tl.load(dk_out_ptr + dout_off + cols1).to(tl.float32)
            rstd = tl.load(rstd_ptr + token_idx * total_heads + h).to(tl.float32)
            if HAS_ROPE:
                dn0 = _round_to_input_dtype(
                    _round_to_input_dtype(do0 * c0, DTYPE_CODE) + _round_to_input_dtype(do1 * s1, DTYPE_CODE),
                    DTYPE_CODE,
                )
                dn1 = _round_to_input_dtype(
                    _round_to_input_dtype(do1 * c1, DTYPE_CODE) - _round_to_input_dtype(do0 * s0, DTYPE_CODE),
                    DTYPE_CODE,
                )
            else:
                dn0, dn1 = do0, do1
            xh0 = x0 * rstd
            xh1 = x1 * rstd
            dot = (tl.sum(dn0 * xh0, axis=0) + tl.sum(dn1 * xh1, axis=0)) / HEAD_DIM
            dx0 = (dn0 - xh0 * dot) * rstd
            dx1 = (dn1 - xh1 * dot) * rstd
            tl.store(dk_in_ptr + in_off + cols0, dx0)
            tl.store(dk_in_ptr + in_off + cols1, dx1)


class _MuseQKNormScaleRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        batch, seq_len, n_q, head_dim = q_c.shape
        n_kv = k_c.shape[2]
        n_tokens = batch * seq_len
        total_heads = n_q + n_kv
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        has_rope = cos is not None and sin is not None
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        rstd = (
            torch.empty((n_tokens, total_heads), device=q_c.device, dtype=torch.float32)
            if (need_grad and n_tokens > 0)
            else q_c
        )

        if has_rope:
            assert cos is not None and sin is not None
            cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
            sin_c = sin if sin.stride(-1) == 1 and sin.stride() == cos_c.stride() else sin.contiguous()
            if sin_c.stride() != cos_c.stride():
                cos_c, sin_c = cos_c.contiguous(), sin_c.contiguous()
            stride_cos_b = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
            stride_cos_s = cos_c.stride(1)
        else:
            cos_c = sin_c = q_c
            stride_cos_b = stride_cos_s = 0

        dtype_code = _dtype_code(q_c.dtype)
        if n_tokens > 0:
            grid = (n_tokens, triton.cdiv(total_heads, _QK_HEADS_PER_BLOCK))
            _qk_norm_rope_fwd_kernel[grid](
                q_c,
                k_c,
                cos_c,
                sin_c,
                q_out,
                k_out,
                rstd,
                n_tokens,
                seq_len,
                stride_cos_b,
                stride_cos_s,
                float(eps),
                float(qk_scale),
                NUM_Q_HEADS=n_q,
                NUM_KV_HEADS=n_kv,
                HEAD_DIM=head_dim,
                HALF_DIM=head_dim // 2,
                HAS_ROPE=has_rope,
                SAVE_RSTD=need_grad,
                DTYPE_CODE=dtype_code,
                HEADS_PER_BLOCK=_QK_HEADS_PER_BLOCK,
                num_warps=2,
            )

        if need_grad:
            if has_rope:
                ctx.save_for_backward(q_c, k_c, rstd, cos_c, sin_c)
            else:
                ctx.save_for_backward(q_c, k_c, rstd)
        ctx.has_rope = has_rope
        ctx.stride_cos_b = stride_cos_b
        ctx.stride_cos_s = stride_cos_s
        ctx.qk_scale = float(qk_scale)
        ctx.dtype_code = dtype_code
        ctx.shapes = (batch, seq_len, n_q, n_kv, head_dim)
        return q_out, k_out

    @staticmethod
    def backward(ctx, grad_q_out: torch.Tensor, grad_k_out: torch.Tensor):
        batch, seq_len, n_q, n_kv, head_dim = ctx.shapes
        n_tokens = batch * seq_len
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        if ctx.has_rope:
            q_c, k_c, rstd, cos_c, sin_c = ctx.saved_tensors
        else:
            q_c, k_c, rstd = ctx.saved_tensors
            cos_c = sin_c = q_c

        if n_tokens == 0 or (not need_dq and not need_dk):
            dq = torch.zeros_like(q_c) if need_dq else None
            dk = torch.zeros_like(k_c) if need_dk else None
            return dq, dk, None, None, None, None

        dq_view = grad_q_out if grad_q_out.stride(-1) == 1 else grad_q_out.contiguous()
        dk_view = grad_k_out if grad_k_out.stride(-1) == 1 else grad_k_out.contiguous()
        dq_in = torch.empty_like(q_c) if need_dq else q_c
        dk_in = torch.empty_like(k_c) if need_dk else k_c
        total_heads = n_q + n_kv
        grid = (n_tokens, triton.cdiv(total_heads, _QK_HEADS_PER_BLOCK))
        _qk_norm_rope_bwd_kernel[grid](
            dq_view,
            dk_view,
            q_c,
            k_c,
            cos_c,
            sin_c,
            rstd,
            dq_in,
            dk_in,
            n_tokens,
            seq_len,
            ctx.stride_cos_b,
            ctx.stride_cos_s,
            dq_view.stride(0),
            dq_view.stride(1),
            dq_view.stride(2),
            dk_view.stride(0),
            dk_view.stride(1),
            dk_view.stride(2),
            ctx.qk_scale,
            NUM_Q_HEADS=n_q,
            NUM_KV_HEADS=n_kv,
            HEAD_DIM=head_dim,
            HALF_DIM=head_dim // 2,
            HAS_ROPE=ctx.has_rope,
            NEED_DQ=need_dq,
            NEED_DK=need_dk,
            DTYPE_CODE=ctx.dtype_code,
            HEADS_PER_BLOCK=_QK_HEADS_PER_BLOCK,
            num_warps=2,
        )
        return (dq_in if need_dq else None), (dk_in if need_dk else None), None, None, None, None


def muse_qk_norm_scale_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous ``[B, S, H, D]`` unweighted Q/K RMSNorm, ``* qk_scale`` on Q, and optional split-half RoPE."""
    return _MuseQKNormScaleRopeFn.apply(q, k, cos, sin, eps, qk_scale)


# ---------------------------------------------------------------------------
# 3. Fused Attention Output Sigmoid Gate: attn_output * torch.sigmoid(gate)
# ---------------------------------------------------------------------------


def _sigmoid_mul_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_fwd_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    n_rows,
    width,
    stride_a,
    stride_g,
    DTYPE_CODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        sb = _round_to_input_dtype(tl.sigmoid(g), DTYPE_CODE)
        tl.store(out_ptr + row * width + cols, a * sb, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_bwd_kernel(
    dout_ptr,
    a_ptr,
    g_ptr,
    da_ptr,
    dg_ptr,
    n_rows,
    width,
    stride_dout,
    stride_a,
    stride_g,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        sb = _round_to_input_dtype(tl.sigmoid(g), DTYPE_CODE)
        if NEED_DA:
            tl.store(da_ptr + row * width + cols, dout * sb, mask=mask)
        if NEED_DG:
            a = tl.load(a_ptr + row * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
            ds = _round_to_input_dtype(dout * a, DTYPE_CODE)
            dg = ds * sb * (1.0 - sb)
            tl.store(dg_ptr + row * width + cols, dg, mask=mask)


class _MuseSigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        shape = attn_output.shape
        width = shape[-1]
        a_2d = (
            attn_output.contiguous().view(-1, width)
            if attn_output.stride(-1) != 1
            else attn_output.reshape(-1, width)
        )
        g_2d = gate.contiguous().view(-1, width) if gate.stride(-1) != 1 else gate.reshape(-1, width)
        n_rows = a_2d.shape[0]
        out = torch.empty((n_rows, width), device=a_2d.device, dtype=a_2d.dtype)
        dtype_code = _dtype_code(a_2d.dtype)
        if n_rows > 0:
            grid, tile = _sigmoid_mul_launch(n_rows, width)
            _sigmoid_mul_fwd_kernel[grid](
                a_2d,
                g_2d,
                out,
                n_rows,
                width,
                a_2d.stride(0),
                g_2d.stride(0),
                DTYPE_CODE=dtype_code,
                **tile,
            )
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(a_2d, g_2d)
        ctx.shape = shape
        ctx.n_rows = n_rows
        ctx.width = width
        ctx.dtype_code = dtype_code
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_da = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        a_2d, g_2d = ctx.saved_tensors
        n_rows, width = ctx.n_rows, ctx.width
        if n_rows == 0 or (not need_da and not need_dg):
            da = torch.zeros(ctx.shape, device=a_2d.device, dtype=a_2d.dtype) if need_da else None
            dg = torch.zeros(ctx.shape, device=g_2d.device, dtype=g_2d.dtype) if need_dg else None
            return da, dg

        dout_2d = (
            grad_out.contiguous().view(n_rows, width)
            if grad_out.stride(-1) != 1
            else grad_out.reshape(n_rows, width)
        )
        da_2d = torch.empty((n_rows, width), device=a_2d.device, dtype=a_2d.dtype) if need_da else dout_2d
        dg_2d = torch.empty((n_rows, width), device=g_2d.device, dtype=g_2d.dtype) if need_dg else dout_2d
        grid, tile = _sigmoid_mul_launch(n_rows, width)
        _sigmoid_mul_bwd_kernel[grid](
            dout_2d,
            a_2d,
            g_2d,
            da_2d,
            dg_2d,
            n_rows,
            width,
            dout_2d.stride(0),
            a_2d.stride(0),
            g_2d.stride(0),
            NEED_DA=need_da,
            NEED_DG=need_dg,
            DTYPE_CODE=ctx.dtype_code,
            **tile,
        )
        return (da_2d.view(ctx.shape) if need_da else None), (dg_2d.view(ctx.shape) if need_dg else None)


def muse_sigmoid_mul(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused ``attn_output * torch.sigmoid(gate)`` matching PyTorch's intermediate rounding."""
    return _MuseSigmoidMulFn.apply(attn_output, gate)


# ---------------------------------------------------------------------------
# 4. Supervised-Token Chunked Linear + bf16-Softcap + fp32 Cross-Entropy
# ---------------------------------------------------------------------------


@triton.jit
def _softcap_logit(raw, output_multiplier, softcap, DTYPE_CODE: tl.constexpr):
    c1 = _round_to_input_dtype(raw * output_multiplier, DTYPE_CODE)
    c2 = _round_to_input_dtype(c1 / softcap, DTYPE_CODE)
    c3 = _round_to_input_dtype(tanh(c2), DTYPE_CODE)
    c4 = _round_to_input_dtype(c3 * softcap, DTYPE_CODE)
    return c3, c4


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "stride_row", "output_multiplier", "softcap"])
def _muse_softcap_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    denom_ptr,
    losses_ptr,
    preds_ptr,
    n_rows,
    vocab_size,
    stride_row,
    output_multiplier,
    softcap,
    NEED_GRAD: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    row_base = logits_ptr + row * stride_row
    m = -float("inf")
    d = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros((), dtype=tl.int64)

    start_v = 0
    while start_v < vocab_size:
        cols = start_v + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        raw = tl.load(row_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
        _, c4 = _softcap_logit(raw, output_multiplier, softcap, DTYPE_CODE)
        c4_masked = tl.where(mask, c4, -float("inf"))

        tile_max = tl.max(c4_masked, axis=0)
        m_new = tl.maximum(m, tile_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(c4_masked - m_new), axis=0)
        m = m_new

        tile_arg = tl.argmax(c4_masked, axis=0)
        take = tile_max > best_val
        best_idx = tl.where(take, (start_v + tile_arg).to(tl.int64), best_idx)
        best_val = tl.where(take, tile_max, best_val)
        start_v += BLOCK_V

    y = tl.load(targets_ptr + row).to(tl.int64)
    raw_y = tl.load(row_base + y).to(tl.float32)
    _, c4_y = _softcap_logit(raw_y, output_multiplier, softcap, DTYPE_CODE)
    lse = m + tl.log(d)
    tl.store(losses_ptr + row, lse - c4_y)
    tl.store(preds_ptr + row, best_idx)

    if NEED_GRAD:
        inv_denom = 1.0 / tl.load(denom_ptr).to(tl.float32)
        start_v = 0
        while start_v < vocab_size:
            cols = start_v + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            raw = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            c3, c4 = _softcap_logit(raw, output_multiplier, softcap, DTYPE_CODE)
            prob = tl.exp(c4 - lse)
            ind = tl.where(cols == y, 1.0, 0.0)
            dz = (prob - ind) * inv_denom
            dc4 = _round_to_input_dtype(dz, DTYPE_CODE)
            dc3 = _round_to_input_dtype(dc4 * softcap, DTYPE_CODE)
            dc2 = _round_to_input_dtype(dc3 * (1.0 - c3 * c3), DTYPE_CODE)
            dc1 = _round_to_input_dtype(dc2 / softcap, DTYPE_CODE)
            dx = dc1 * output_multiplier
            tl.store(row_base + cols, dx, mask=mask)
            start_v += BLOCK_V


class _SupervisedMuseLinearSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        valid_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        valid_targets: torch.Tensor,
        denom_fp32: torch.Tensor,
        output_multiplier: float,
        softcap: float,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = valid_hidden.shape
        vocab_size = weight.shape[0]
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_dh or need_dw or need_db

        d_hidden = torch.empty_like(valid_hidden) if need_dh else None
        d_weight = torch.zeros((vocab_size, hidden_dim), device=weight.device, dtype=torch.float32) if need_dw else None
        d_bias = torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32) if need_db else None

        losses = torch.empty((n_rows,), device=valid_hidden.device, dtype=torch.float32)
        preds = torch.empty((n_rows,), device=valid_hidden.device, dtype=torch.int64)
        dtype_code = _dtype_code(valid_hidden.dtype)
        block_v, warps = (1024, 4) if vocab_size <= 2048 else ((4096, 16) if vocab_size <= 32768 else (8192, 16))

        w_detached = weight.detach()
        b_detached = bias.detach() if bias is not None else None

        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            c_len = stop - start
            h_chunk = valid_hidden[start:stop]
            t_chunk = valid_targets[start:stop]
            logits_chunk = F.linear(h_chunk, w_detached, b_detached)
            _muse_softcap_ce_fwd_bwd_kernel[(c_len,)](
                logits_chunk,
                t_chunk,
                denom_fp32,
                losses[start:stop],
                preds[start:stop],
                c_len,
                vocab_size,
                logits_chunk.stride(0),
                float(output_multiplier),
                float(softcap),
                NEED_GRAD=need_grad,
                DTYPE_CODE=dtype_code,
                BLOCK_V=block_v,
                num_warps=warps,
            )
            if need_dh:
                assert d_hidden is not None
                torch.matmul(logits_chunk, w_detached, out=d_hidden[start:stop])
            if need_dw:
                assert d_weight is not None
                d_weight.addmm_(logits_chunk.float().T, h_chunk.float())
            if need_db:
                assert d_bias is not None
                d_bias.add_(logits_chunk.float().sum(dim=0))

        loss = losses.sum() / denom_fp32
        correct = (preds == valid_targets).sum()
        accuracy = correct.to(torch.float32) / n_rows

        saved: list[torch.Tensor] = []
        if d_hidden is not None:
            saved.append(d_hidden)
        if d_weight is not None:
            saved.append(d_weight.to(weight.dtype))
        if d_bias is not None:
            assert bias is not None
            saved.append(d_bias.to(bias.dtype))
        ctx.save_for_backward(*saved)
        ctx.has_dh = d_hidden is not None
        ctx.has_dw = d_weight is not None
        ctx.has_db = d_bias is not None
        ctx.mark_non_differentiable(accuracy)
        return loss, accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor):
        saved = list(ctx.saved_tensors)
        idx = 0
        dh = dw = db = None
        if ctx.has_dh:
            dh = saved[idx]
            idx += 1
            dh = dh * grad_loss.to(device=dh.device, dtype=dh.dtype)
        if ctx.has_dw:
            dw = saved[idx]
            idx += 1
            dw = dw * grad_loss.to(device=dw.device, dtype=dw.dtype)
        if ctx.has_db:
            db = saved[idx]
            db = db * grad_loss.to(device=db.device, dtype=db.dtype)
        return dh, dw, db, None, None, None, None, None


def muse_supervised_linear_softcap_ce(
    valid_hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    valid_targets: torch.Tensor,
    denom_fp32: torch.Tensor,
    *,
    output_multiplier: float,
    softcap: float,
    chunk_rows: int = DEFAULT_SOFTCAP_CE_CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked ``lm_head`` projection + exact eager ``bf16`` softcap + ``fp32`` CE over supervised tokens only."""
    return _SupervisedMuseLinearSoftcapCEFn.apply(
        valid_hidden,
        weight,
        bias,
        valid_targets,
        denom_fp32,
        output_multiplier,
        softcap,
        chunk_rows,
    )
