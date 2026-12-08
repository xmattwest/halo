"""Fused CUDA autograd path for standard PEFT ``lora.Linear`` layers (``HALO_FUSED_PEFT_LORA``): preserves exact
``bf16``/``fp16`` dropout RNG order while folding ``* scaling``, ``+ base_out``, ``grad_out * scaling``, and
``dx_base + dx_lora`` into cuBLAS ``addmm`` epilogues."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora import layer as peft_lora_layer

from halo.env import env_flag

SUPPORTED_PEFT_LORA_DTYPES = (torch.bfloat16, torch.float16)
UPSTREAM_PEFT_LINEAR_FORWARD = peft_lora_layer.Linear.forward
_PEFT_LINEAR_PARAMETERS = ("self", "x", "args", "kwargs")


def uses_fused_peft_lora() -> bool:
    """Read per call so tests and parity bisections toggle ``HALO_FUSED_PEFT_LORA`` without reinstalling patches."""
    return env_flag("HALO_FUSED_PEFT_LORA", True)


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_tensor(t: object) -> bool:
    """Plain ``torch.Tensor`` (rejects ``DTensor``, ``Params4bit`` storage wrappers, and other subclasses)."""
    return type(t) is torch.Tensor


def _is_plain_param(p: object, device: torch.device, dtype: torch.dtype) -> bool:
    return (
        type(p) is nn.Parameter
        and type(p.data) is torch.Tensor
        and p.is_cuda
        and p.device == device
        and p.dtype == dtype
        and (not p.numel() or bool(p.data_ptr()))
    )


class _FusedPeftLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = w_base.shape[0]
        x_2d = x.contiguous().view(-1, in_features) if x.stride(-1) != 1 else x.reshape(-1, in_features)
        n_rows = x_2d.shape[0]
        use_dropout = training and dropout_p > 0.0

        with torch.amp.autocast("cuda", enabled=False):
            # 1. Base projection runs first, matching stock PEFT's call order before dropout RNG draw.
            out_2d = F.linear(x_2d, w_base, b_base)
            # 2. Exact ATen native_dropout on x in its native shape/dtype preserves 100% Philox RNG parity.
            if use_dropout:
                x_d, drop_mask = torch.ops.aten.native_dropout(x, dropout_p, True)
                x_d_2d = x_d.view(n_rows, in_features)
            else:
                x_d_2d = x_2d
                drop_mask = x_2d
            # 3. Low-rank projection + in-place cuBLAS epilogue `out = 1.0 * out + scaling * (h @ B.T)`.
            h_2d = F.linear(x_d_2d, w_a)
            out_2d.addmm_(h_2d, w_b.t(), beta=1.0, alpha=scaling)

        need_dx = ctx.needs_input_grad[0]
        need_dw_base = ctx.needs_input_grad[1]
        need_db_base = b_base is not None and ctx.needs_input_grad[2]
        need_dw_a = ctx.needs_input_grad[3]
        need_dw_b = ctx.needs_input_grad[4]

        saved: list[torch.Tensor] = []
        if need_dw_base:
            saved.append(x_2d)
        if need_dw_a:
            saved.append(x_d_2d)
        if need_dw_b:
            saved.append(h_2d)
        if need_dx and use_dropout:
            saved.append(drop_mask)
        if need_dx:
            saved.append(w_base)
        if need_dx:
            saved.append(w_a)
        if need_dx or need_dw_a:
            saved.append(w_b)
        ctx.save_for_backward(*saved)

        ctx.orig_shape = orig_shape
        ctx.dims = (n_rows, in_features, out_features, w_a.shape[0])
        ctx.scaling = float(scaling)
        ctx.use_dropout = use_dropout
        ctx.inv_keep_prob = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0
        ctx.flags = (need_dx, need_dw_base, need_db_base, need_dw_a, need_dw_b)
        return out_2d.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx, need_dw_base, need_db_base, need_dw_a, need_dw_b = ctx.flags
        if not any(ctx.flags):
            return None, None, None, None, None, None, None, None

        n_rows, in_features, out_features, rank = ctx.dims
        scaling = ctx.scaling
        use_dropout = ctx.use_dropout

        it = iter(ctx.saved_tensors)
        x_2d = next(it) if need_dw_base else None
        x_d_2d = next(it) if need_dw_a else None
        h_2d = next(it) if need_dw_b else None
        drop_mask = next(it) if (need_dx and use_dropout) else None
        w_base = next(it) if need_dx else None
        w_a = next(it) if need_dx else None
        w_b = next(it) if (need_dx or need_dw_a) else None

        g_2d = (
            grad_out.contiguous().view(n_rows, out_features)
            if grad_out.stride(-1) != 1
            else grad_out.reshape(n_rows, out_features)
        )

        dw_b = None
        if need_dw_b:
            assert h_2d is not None
            dw_b = torch.empty((out_features, rank), device=g_2d.device, dtype=g_2d.dtype)
            torch.addmm(dw_b, g_2d.t(), h_2d, beta=0.0, alpha=scaling, out=dw_b)

        d_h = None
        if need_dx or need_dw_a:
            assert w_b is not None
            d_h = torch.empty((n_rows, rank), device=g_2d.device, dtype=g_2d.dtype)
            torch.addmm(d_h, g_2d, w_b, beta=0.0, alpha=scaling, out=d_h)

        dw_a = None
        if need_dw_a:
            assert d_h is not None and x_d_2d is not None
            dw_a = torch.matmul(d_h.t(), x_d_2d)

        dx = None
        if need_dx:
            assert d_h is not None and w_a is not None and w_base is not None
            if use_dropout:
                assert drop_mask is not None
                d_x_d = torch.matmul(d_h, w_a)
                dx = torch.ops.aten.native_dropout_backward(
                    d_x_d.view(ctx.orig_shape), drop_mask, ctx.inv_keep_prob
                )
                dx.view(n_rows, in_features).addmm_(g_2d, w_base, beta=1.0, alpha=1.0)
            else:
                dx_2d = torch.matmul(g_2d, w_base)
                dx_2d.addmm_(d_h, w_a, beta=1.0, alpha=1.0)
                dx = dx_2d.view(ctx.orig_shape)

        dw_base = torch.matmul(g_2d.t(), x_2d) if (need_dw_base and x_2d is not None) else None
        db_base = g_2d.sum(dim=0) if need_db_base else None
        return dx, dw_base, db_base, dw_a, dw_b, None, None, None


def fused_peft_lora_linear(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    *,
    scaling: float,
    dropout_p: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """Fused ``base_layer(x) + lora_B(lora_A(dropout(x))) * scaling`` on CUDA ``bf16``/``fp16`` tensors."""
    return _FusedPeftLoraLinearFn.apply(x, w_base, b_base, w_a, w_b, float(scaling), float(dropout_p), bool(training))


def _peft_linear_forward(upstream: Callable) -> Callable:
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            not args
            and not kwargs
            and uses_fused_peft_lora()
            and type(self) is peft_lora_layer.Linear
            and not self.disable_adapters
            and not self.merged
            and not self.fan_in_fan_out
            and not getattr(self, "is_target_conv_1d_layer", False)
            and _is_plain_tensor(x)
            and x.is_cuda
            and x.dtype in SUPPORTED_PEFT_LORA_DTYPES
            and x.dim() >= 2
            and x.numel() > 0
            and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == x.dtype)
        ):
            active = [name for name in self.active_adapters if name in self.lora_A]
            if len(active) == 1:
                adapter = active[0]
                base = self.base_layer
                mod_a = self.lora_A[adapter]
                mod_b = self.lora_B[adapter]
                drop_mod = self.lora_dropout[adapter]
                if (
                    adapter not in self.lora_variant
                    and not self.lora_bias.get(adapter, False)
                    and type(base) is nn.Linear
                    and type(base).forward is nn.Linear.forward
                    and _has_no_hooks(base)
                    and type(mod_a) is nn.Linear
                    and type(mod_b) is nn.Linear
                    and _has_no_hooks(mod_a)
                    and _has_no_hooks(mod_b)
                    and mod_a.bias is None
                    and mod_b.bias is None
                    and type(drop_mod) in (nn.Identity, nn.Dropout)
                    and _has_no_hooks(drop_mod)
                    and not getattr(drop_mod, "inplace", False)
                ):
                    dev, dt = x.device, x.dtype
                    w_base, b_base = base.weight, base.bias
                    w_a, w_b = mod_a.weight, mod_b.weight
                    drop_p = float(drop_mod.p) if type(drop_mod) is nn.Dropout else 0.0
                    drop_train = bool(drop_mod.training) and drop_p > 0.0
                    if (
                        _is_plain_param(w_base, dev, dt)
                        and (b_base is None or _is_plain_param(b_base, dev, dt))
                        and _is_plain_param(w_a, dev, dt)
                        and _is_plain_param(w_b, dev, dt)
                        and (x.is_contiguous() or not drop_train)
                    ):
                        return _FusedPeftLoraLinearFn.apply(
                            x,
                            w_base,
                            b_base,
                            w_a,
                            w_b,
                            float(self.scaling[adapter]),
                            drop_p,
                            drop_train,
                        )
        return upstream(self, x, *args, **kwargs)

    return forward


_PATCHED_PEFT_LINEAR_FORWARD = _peft_linear_forward(UPSTREAM_PEFT_LINEAR_FORWARD)


def apply_peft_lora_patches() -> None:
    """Install the fused CUDA ``lora.Linear.forward`` fast path. Idempotent."""
    cls = peft_lora_layer.Linear
    if cls.forward is _PATCHED_PEFT_LINEAR_FORWARD:
        return
    names = tuple(inspect.signature(cls.forward).parameters)
    if names != _PEFT_LINEAR_PARAMETERS:
        raise RuntimeError(
            f"{cls.__qualname__}.forward takes {names}, expected {_PEFT_LINEAR_PARAMETERS} for _peft_linear_forward."
        )
    cls.forward = _PATCHED_PEFT_LINEAR_FORWARD
