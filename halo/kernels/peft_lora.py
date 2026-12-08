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
_PACKED_SLAB_ATTR = "_packed_dual_lora_base_slab"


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


class _FusedPackedDualPeftLoraLinearFn(torch.autograd.Function):
    """Fused dual ``[proj_g(x) | proj_u(x)]`` over a shared ``[2*M, H]`` frozen base slab and two PEFT LoRA pairs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gu_slab: torch.Tensor,
        w_ag: torch.Tensor,
        w_bg: torch.Tensor,
        w_au: torch.Tensor,
        w_bu: torch.Tensor,
        scale_g: float,
        scale_u: float,
        drop_pg: float,
        drop_train_g: bool,
        drop_pu: float,
        drop_train_u: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        two_m = gu_slab.shape[0]
        m = two_m // 2
        r_g = w_ag.shape[0]
        r_u = w_au.shape[0]
        x_2d = x.contiguous().view(-1, in_features) if x.stride(-1) != 1 else x.reshape(-1, in_features)
        n_rows = x_2d.shape[0]
        use_dg = drop_train_g and drop_pg > 0.0
        use_du = drop_train_u and drop_pu > 0.0

        with torch.amp.autocast("cuda", enabled=False):
            gu_2d = F.linear(x_2d, gu_slab)
            if not use_dg and not use_du:
                w_a_cat = torch.cat((w_ag, w_au), dim=0)
                h_gu = F.linear(x_2d, w_a_cat)
                h_g = h_gu[:, :r_g]
                h_u = h_gu[:, r_g:]
                x_dg_2d = x_du_2d = x_2d
                mask_g = mask_u = x_2d
            else:
                if use_dg:
                    x_dg, mask_g = torch.ops.aten.native_dropout(x, drop_pg, True)
                    x_dg_2d = x_dg.view(n_rows, in_features)
                else:
                    x_dg_2d = x_2d
                    mask_g = x_2d
                h_g = F.linear(x_dg_2d, w_ag)
                if use_du:
                    x_du, mask_u = torch.ops.aten.native_dropout(x, drop_pu, True)
                    x_du_2d = x_du.view(n_rows, in_features)
                else:
                    x_du_2d = x_2d
                    mask_u = x_2d
                h_u = F.linear(x_du_2d, w_au)
            gu_2d[:, :m].addmm_(h_g, w_bg.t(), beta=1.0, alpha=scale_g)
            gu_2d[:, m:].addmm_(h_u, w_bu.t(), beta=1.0, alpha=scale_u)

        if any(ctx.needs_input_grad[:6]):
            ctx.save_for_backward(x_dg_2d, x_du_2d, h_g, h_u, mask_g, mask_u, gu_slab, w_ag, w_bg, w_au, w_bu)
        ctx.orig_shape = orig_shape
        ctx.dims = (n_rows, in_features, m, r_g, r_u)
        ctx.scales = (float(scale_g), float(scale_u))
        ctx.drops = (
            use_dg,
            1.0 / (1.0 - drop_pg) if use_dg else 1.0,
            use_du,
            1.0 / (1.0 - drop_pu) if use_du else 1.0,
        )
        return gu_2d.view(*orig_shape[:-1], two_m)

    @staticmethod
    def backward(ctx, grad_gu: torch.Tensor):
        need_dx, _, need_dw_ag, need_dw_bg, need_dw_au, need_dw_bu = ctx.needs_input_grad[:6]
        if not (need_dx or need_dw_ag or need_dw_bg or need_dw_au or need_dw_bu):
            return (None,) * 12

        x_dg_2d, x_du_2d, h_g, h_u, mask_g, mask_u, gu_slab, w_ag, w_bg, w_au, w_bu = ctx.saved_tensors
        n_rows, in_features, m, r_g, r_u = ctx.dims
        scale_g, scale_u = ctx.scales
        use_dg, inv_keep_g, use_du, inv_keep_u = ctx.drops
        g_gu = (
            grad_gu.contiguous().view(n_rows, 2 * m)
            if grad_gu.stride(-1) != 1
            else grad_gu.reshape(n_rows, 2 * m)
        )
        g_g = g_gu[:, :m]
        g_u = g_gu[:, m:]

        with torch.amp.autocast("cuda", enabled=False):
            dw_bg = None
            if need_dw_bg:
                dw_bg = torch.empty((m, r_g), device=g_gu.device, dtype=g_gu.dtype)
                dw_bg.addmm_(g_g.t(), h_g, beta=0.0, alpha=scale_g)

            dw_bu = None
            if need_dw_bu:
                dw_bu = torch.empty((m, r_u), device=g_gu.device, dtype=g_gu.dtype)
                dw_bu.addmm_(g_u.t(), h_u, beta=0.0, alpha=scale_u)

            need_dhg = need_dx or need_dw_ag
            need_dhu = need_dx or need_dw_au
            d_hg = None
            d_hu = None
            if need_dhg:
                d_hg = torch.empty((n_rows, r_g), device=g_gu.device, dtype=g_gu.dtype)
                d_hg.addmm_(g_g, w_bg, beta=0.0, alpha=scale_g)
            if need_dhu:
                d_hu = torch.empty((n_rows, r_u), device=g_gu.device, dtype=g_gu.dtype)
                d_hu.addmm_(g_u, w_bu, beta=0.0, alpha=scale_u)

            dw_ag = torch.matmul(d_hg.t(), x_dg_2d) if (need_dw_ag and d_hg is not None) else None
            dw_au = torch.matmul(d_hu.t(), x_du_2d) if (need_dw_au and d_hu is not None) else None

            dx = None
            if need_dx:
                dx_2d = torch.matmul(g_gu, gu_slab)
                if d_hg is not None:
                    if use_dg:
                        d_xg = torch.ops.aten.native_dropout_backward(
                            torch.matmul(d_hg, w_ag).view(ctx.orig_shape), mask_g, inv_keep_g
                        )
                        dx_2d.add_(d_xg.view(n_rows, in_features))
                    else:
                        dx_2d.addmm_(d_hg, w_ag, beta=1.0, alpha=1.0)
                if d_hu is not None:
                    if use_du:
                        d_xu = torch.ops.aten.native_dropout_backward(
                            torch.matmul(d_hu, w_au).view(ctx.orig_shape), mask_u, inv_keep_u
                        )
                        dx_2d.add_(d_xu.view(n_rows, in_features))
                    else:
                        dx_2d.addmm_(d_hu, w_au, beta=1.0, alpha=1.0)
                dx = dx_2d.view(ctx.orig_shape)

        return dx, None, dw_ag, dw_bg, dw_au, dw_bu, None, None, None, None, None, None


def _extract_frozen_lora(
    mod: object, dev: torch.device, dt: torch.dtype, x_contiguous: bool
) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter, float, float, bool] | None:
    if (
        type(mod) is not peft_lora_layer.Linear
        or not _has_no_hooks(mod)
        or mod.disable_adapters
        or mod.merged
        or mod.fan_in_fan_out
        or getattr(mod, "is_target_conv_1d_layer", False)
    ):
        return None
    active = [name for name in mod.active_adapters if name in mod.lora_A]
    if len(active) != 1:
        return None
    adapter = active[0]
    base = mod.base_layer
    mod_a = mod.lora_A[adapter]
    mod_b = mod.lora_B[adapter]
    drop_mod = mod.lora_dropout[adapter]
    if (
        adapter in mod.lora_variant
        or mod.lora_bias.get(adapter, False)
        or type(base) is not nn.Linear
        or type(base).forward is not nn.Linear.forward
        or not _has_no_hooks(base)
        or base.bias is not None
        or type(mod_a) is not nn.Linear
        or type(mod_b) is not nn.Linear
        or not _has_no_hooks(mod_a)
        or not _has_no_hooks(mod_b)
        or mod_a.bias is not None
        or mod_b.bias is not None
        or type(drop_mod) not in (nn.Identity, nn.Dropout)
        or not _has_no_hooks(drop_mod)
        or getattr(drop_mod, "inplace", False)
    ):
        return None
    drop_p = float(drop_mod.p) if type(drop_mod) is nn.Dropout else 0.0
    drop_train = bool(drop_mod.training) and drop_p > 0.0
    if drop_train and not x_contiguous:
        return None
    w_base, w_a, w_b = base.weight, mod_a.weight, mod_b.weight
    if (
        w_base.requires_grad
        or not _is_plain_param(w_base, dev, dt)
        or not w_base.is_contiguous()
        or not _is_plain_param(w_a, dev, dt)
        or not _is_plain_param(w_b, dev, dt)
    ):
        return None
    return w_base, w_a, w_b, float(mod.scaling[adapter]), drop_p, drop_train


def _resolve_packed_dual_base_slab(owner: nn.Module, w_g: nn.Parameter, w_u: nn.Parameter) -> torch.Tensor | None:
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return None
    if w_g.shape != w_u.shape or w_g.dim() != 2 or w_g.numel() == 0:
        return None
    m, h = w_g.shape
    slab = getattr(owner, _PACKED_SLAB_ATTR, None)
    elem_bytes = w_g.element_size()
    if (
        type(slab) is torch.Tensor
        and slab.device == w_g.device
        and slab.dtype == w_g.dtype
        and slab.shape == (2 * m, h)
        and slab.is_contiguous()
        and w_g.data_ptr() == slab.data_ptr()
        and w_u.data_ptr() == slab.data_ptr() + m * h * elem_bytes
    ):
        return slab
    with torch.no_grad():
        slab = torch.empty((2 * m, h), device=w_g.device, dtype=w_g.dtype)
        slab[:m].copy_(w_g.data)
        slab[m:].copy_(w_u.data)
        w_g.data = slab.narrow(0, 0, m)
        w_u.data = slab.narrow(0, m, m)
    setattr(owner, _PACKED_SLAB_ATTR, slab)
    return slab


def try_fused_packed_dual_peft_lora_linear(
    x: torch.Tensor,
    proj_g: nn.Module,
    proj_u: nn.Module,
    *,
    slab_owner: nn.Module,
) -> torch.Tensor | None:
    """Return fused ``[proj_g(x) | proj_u(x)]`` over a zero-extra-VRAM narrow-aliased base slab, or ``None``."""
    if (
        not uses_fused_peft_lora()
        or not _is_plain_tensor(x)
        or not x.is_cuda
        or x.dtype not in SUPPORTED_PEFT_LORA_DTYPES
        or x.dim() < 2
        or x.numel() == 0
        or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype)
    ):
        return None
    dev, dt = x.device, x.dtype
    x_contig = x.is_contiguous()
    pair_g = _extract_frozen_lora(proj_g, dev, dt, x_contig)
    if pair_g is None:
        return None
    pair_u = _extract_frozen_lora(proj_u, dev, dt, x_contig)
    if pair_u is None:
        return None
    w_bg_base, w_ag, w_bg, scale_g, drop_pg, drop_tg = pair_g
    w_bu_base, w_au, w_bu, scale_u, drop_pu, drop_tu = pair_u
    slab = _resolve_packed_dual_base_slab(slab_owner, w_bg_base, w_bu_base)
    if slab is None:
        return None
    return _FusedPackedDualPeftLoraLinearFn.apply(
        x, slab, w_ag, w_bg, w_au, w_bu, scale_g, scale_u, drop_pg, drop_tg, drop_pu, drop_tu
    )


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
