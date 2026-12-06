"""Fused CUDA autograd path for standard single-adapter ``bf16``/``fp16`` PEFT ``Linear`` layers, folding
``scaling * (h @ B.T) + base_out`` into ``addmm_`` in forward and eliminating intermediate ``* scaling`` and
``dx_base + dx_lora`` elementwise kernels in backward."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora import layer as peft_lora_layer

from halo.env import fused_peft_lora_enabled

_SUPPORTED_COMPUTE_DTYPES = (torch.bfloat16, torch.float16)
UPSTREAM_PEFT_LORA_LINEAR_FORWARD = peft_lora_layer.Linear.forward


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_parameter(param: torch.Tensor | None, *, allow_none: bool = False) -> bool:
    if param is None:
        return allow_none
    return (
        type(param) is nn.Parameter
        and type(param.data) is torch.Tensor
        and not param.is_meta
        and (not param.numel() or bool(param.data_ptr()))
    )


def _as_2d(t: torch.Tensor) -> torch.Tensor:
    cols = t.shape[-1]
    return t.contiguous().view(-1, cols) if t.stride(-1) != 1 else t.reshape(-1, cols)


def _scaled_mm(mat1: torch.Tensor, mat2: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute ``alpha * (mat1 @ mat2)`` in one cuBLAS launch without an intermediate ``* alpha`` kernel."""
    rows, cols = mat1.shape[0], mat2.shape[1]
    if rows == 0 or cols == 0 or mat1.shape[1] == 0:
        return mat1.new_zeros((rows, cols))
    if alpha == 1.0:
        return torch.mm(mat1, mat2)
    zero = mat1.new_zeros(()).expand(rows, cols)
    return torch.addmm(zero, mat1, mat2, beta=0.0, alpha=alpha)


class _FusedPeftLoraLinearIdentityFn(torch.autograd.Function):
    """Single-adapter LoRA linear when ``lora_dropout`` is inactive, fusing ``out.addmm_`` and ``dx.addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_features = weight.shape[0]
        x_2d = _as_2d(x)
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out_2d = x_2d.new_empty((0, out_features))
            h = x_2d.new_empty((0, lora_a.shape[0]))
        else:
            out_2d = torch.mm(x_2d, weight.t()) if bias is None else torch.addmm(bias, x_2d, weight.t())
            h = torch.mm(x_2d, lora_a.t())
            if scaling != 0.0:
                out_2d.addmm_(h, lora_b.t(), beta=1.0, alpha=scaling)

        need_dx, need_dw, need_dbias, need_da, need_db = ctx.needs_input_grad[:5]
        ctx.has_bias = bias is not None
        ctx.scaling = float(scaling)
        ctx.orig_shape = orig_shape
        ctx.out_features = out_features
        ctx.n_rows = n_rows
        ctx.save_x = bool(need_da or need_dw)
        ctx.save_h = bool(need_db)
        saved: list[torch.Tensor] = [weight, lora_a, lora_b]
        if ctx.save_x:
            saved.append(x_2d)
        if ctx.save_h:
            saved.append(h)
        ctx.save_for_backward(*saved)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.bias_shape = bias.shape if bias is not None else None
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx, need_dw, need_dbias, need_da, need_db = ctx.needs_input_grad[:5]
        saved = list(ctx.saved_tensors)
        weight, lora_a, lora_b = saved[0], saved[1], saved[2]
        idx = 3
        x_2d = saved[idx] if ctx.save_x else None
        if ctx.save_x:
            idx += 1
        h = saved[idx] if ctx.save_h else None

        g_2d = _as_2d(grad_out)
        scaling = ctx.scaling
        n_rows = ctx.n_rows

        if n_rows == 0:
            dx = grad_out.new_zeros(ctx.orig_shape) if need_dx else None
            dw = torch.zeros_like(weight) if need_dw else None
            dbias = grad_out.new_zeros(ctx.bias_shape, dtype=ctx.bias_dtype) if (ctx.has_bias and need_dbias) else None
            da = torch.zeros_like(lora_a) if need_da else None
            db = torch.zeros_like(lora_b) if need_db else None
            return dx, dw, dbias, da, db, None

        db = _scaled_mm(g_2d.t(), h, scaling) if (need_db and h is not None) else None
        dh = _scaled_mm(g_2d, lora_b, scaling) if (need_da or (need_dx and scaling != 0.0)) else None
        da = torch.mm(dh.t(), x_2d) if (need_da and dh is not None and x_2d is not None) else None

        dx = None
        if need_dx:
            dx_2d = torch.mm(g_2d, weight)
            if dh is not None and scaling != 0.0:
                dx_2d.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
            dx = dx_2d.view(ctx.orig_shape)

        dw = torch.mm(g_2d.t(), x_2d) if (need_dw and x_2d is not None) else None
        dbias = g_2d.sum(dim=0).to(ctx.bias_dtype) if (ctx.has_bias and need_dbias) else None
        return dx, dw, dbias, da, db, None


class _FusedPeftLoraLinearDropoutFn(torch.autograd.Function):
    """Single-adapter LoRA linear when ``lora_dropout`` is active, preserving exact ``bf16`` dropout RNG parity."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_dropped: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_features = weight.shape[0]
        x_2d = _as_2d(x)
        xd_2d = _as_2d(x_dropped)
        n_rows = x_2d.shape[0]
        if n_rows == 0:
            out_2d = x_2d.new_empty((0, out_features))
            h = xd_2d.new_empty((0, lora_a.shape[0]))
        else:
            out_2d = torch.mm(x_2d, weight.t()) if bias is None else torch.addmm(bias, x_2d, weight.t())
            h = torch.mm(xd_2d, lora_a.t())
            if scaling != 0.0:
                out_2d.addmm_(h, lora_b.t(), beta=1.0, alpha=scaling)

        need_dx, need_dxd, need_dw, need_dbias, need_da, need_db = ctx.needs_input_grad[:6]
        ctx.has_bias = bias is not None
        ctx.scaling = float(scaling)
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.save_x = bool(need_dw)
        ctx.save_xd = bool(need_da)
        ctx.save_h = bool(need_db)
        saved: list[torch.Tensor] = [weight, lora_a, lora_b]
        if ctx.save_x:
            saved.append(x_2d)
        if ctx.save_xd:
            saved.append(xd_2d)
        if ctx.save_h:
            saved.append(h)
        ctx.save_for_backward(*saved)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.bias_shape = bias.shape if bias is not None else None
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx, need_dxd, need_dw, need_dbias, need_da, need_db = ctx.needs_input_grad[:6]
        saved = list(ctx.saved_tensors)
        weight, lora_a, lora_b = saved[0], saved[1], saved[2]
        idx = 3
        x_2d = saved[idx] if ctx.save_x else None
        if ctx.save_x:
            idx += 1
        xd_2d = saved[idx] if ctx.save_xd else None
        if ctx.save_xd:
            idx += 1
        h = saved[idx] if ctx.save_h else None

        g_2d = _as_2d(grad_out)
        scaling = ctx.scaling
        n_rows = ctx.n_rows

        if n_rows == 0:
            dx = grad_out.new_zeros(ctx.orig_shape) if need_dx else None
            dxd = grad_out.new_zeros(ctx.orig_shape) if need_dxd else None
            dw = torch.zeros_like(weight) if need_dw else None
            dbias = grad_out.new_zeros(ctx.bias_shape, dtype=ctx.bias_dtype) if (ctx.has_bias and need_dbias) else None
            da = torch.zeros_like(lora_a) if need_da else None
            db = torch.zeros_like(lora_b) if need_db else None
            return dx, dxd, dw, dbias, da, db, None

        db = _scaled_mm(g_2d.t(), h, scaling) if (need_db and h is not None) else None
        dh = _scaled_mm(g_2d, lora_b, scaling) if (need_da or need_dxd) else None
        da = torch.mm(dh.t(), xd_2d) if (need_da and dh is not None and xd_2d is not None) else None
        dx = torch.mm(g_2d, weight).view(ctx.orig_shape) if need_dx else None
        dxd = torch.mm(dh, lora_a).view(ctx.orig_shape) if (need_dxd and dh is not None) else None
        dw = torch.mm(g_2d.t(), x_2d) if (need_dw and x_2d is not None) else None
        dbias = g_2d.sum(dim=0).to(ctx.bias_dtype) if (ctx.has_bias and need_dbias) else None
        return dx, dxd, dw, dbias, da, db, None


def _resolve_fusable_adapter(module: peft_lora_layer.Linear, x: torch.Tensor, args: tuple, kwargs: dict) -> str | None:
    if (
        not fused_peft_lora_enabled()
        or args
        or kwargs
        or module.disable_adapters
        or module.merged
        or getattr(module, "fan_in_fan_out", False)
        or getattr(module, "is_target_conv_1d_layer", False)
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.dim() < 2
    ):
        return None
    active = [name for name in module.active_adapters if name in module.lora_A]
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter in module.lora_variant or module.lora_bias.get(adapter, False):
        return None
    base = module.base_layer
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if not (
        type(base) is nn.Linear
        and type(base).forward is nn.Linear.forward
        and _has_no_hooks(base)
        and type(lora_a) is nn.Linear
        and type(lora_a).forward is nn.Linear.forward
        and lora_a.bias is None
        and _has_no_hooks(lora_a)
        and type(lora_b) is nn.Linear
        and type(lora_b).forward is nn.Linear.forward
        and lora_b.bias is None
        and _has_no_hooks(lora_b)
    ):
        return None
    w, b, a_w, b_w = base.weight, base.bias, lora_a.weight, lora_b.weight
    if not (
        _is_plain_parameter(w)
        and _is_plain_parameter(b, allow_none=True)
        and _is_plain_parameter(a_w)
        and _is_plain_parameter(b_w)
    ):
        return None
    dtype = w.dtype
    if (
        dtype not in _SUPPORTED_COMPUTE_DTYPES
        or x.dtype != dtype
        or a_w.dtype != dtype
        or b_w.dtype != dtype
        or (b is not None and b.dtype != dtype)
    ):
        return None
    return adapter


def fused_peft_lora_linear_forward(self: peft_lora_layer.Linear, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    adapter = _resolve_fusable_adapter(self, x, args, kwargs)
    if adapter is None:
        return UPSTREAM_PEFT_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    base = self.base_layer
    a_w = self.lora_A[adapter].weight
    b_w = self.lora_B[adapter].weight
    dropout = self.lora_dropout[adapter]
    scaling = float(self.scaling[adapter])
    if isinstance(dropout, nn.Identity) or not dropout.training or getattr(dropout, "p", 0.0) == 0.0:
        return _FusedPeftLoraLinearIdentityFn.apply(x, base.weight, base.bias, a_w, b_w, scaling)
    x_dropped = dropout(x)
    return _FusedPeftLoraLinearDropoutFn.apply(x, x_dropped, base.weight, base.bias, a_w, b_w, scaling)


def apply_peft_lora_patches() -> None:
    """Install :func:`fused_peft_lora_linear_forward` on ``peft.tuners.lora.layer.Linear`` once."""
    if peft_lora_layer.Linear.forward is not fused_peft_lora_linear_forward:
        peft_lora_layer.Linear.forward = fused_peft_lora_linear_forward
