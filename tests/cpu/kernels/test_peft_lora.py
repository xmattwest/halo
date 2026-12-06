#!/usr/bin/env python
"""CPU algebraic parity and fallback guards for ``halo/kernels/peft_lora.py``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as peft_lora_layer

from halo.kernels.peft_lora import (
    UPSTREAM_PEFT_LORA_LINEAR_FORWARD,
    _FusedPeftLoraLinearDropoutFn,
    _FusedPeftLoraLinearIdentityFn,
    _resolve_fusable_adapter,
    apply_peft_lora_patches,
)
from tests.common.fake_cuda import CudaLike


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_peft_lora_patches()


def _make_lora_linear(
    *,
    in_features: int = 32,
    out_features: int = 48,
    r: int = 8,
    lora_dropout: float = 0.0,
    bias: bool = False,
    use_dora: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> peft_lora_layer.Linear:
    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)

    torch.manual_seed(17)
    model = get_peft_model(
        _Wrap(),
        LoraConfig(
            r=r,
            lora_alpha=2 * r,
            lora_dropout=lora_dropout,
            target_modules=["proj"],
            use_dora=use_dora,
        ),
    )
    mod = model.base_model.model.proj
    with torch.no_grad():
        mod.lora_A["default"].weight.data = torch.randn_like(mod.lora_A["default"].weight).to(dtype) * 0.1
        mod.lora_B["default"].weight.data = torch.randn_like(mod.lora_B["default"].weight).to(dtype) * 0.1
    return mod


def test_identity_and_dropout_autograd_algebra_match_upstream():
    for has_bias in (False, True):
        for train_base in (False, True):
            mod = _make_lora_linear(bias=has_bias, lora_dropout=0.0, dtype=torch.float32)
            mod.base_layer.weight.requires_grad_(train_base)
            if mod.base_layer.bias is not None:
                mod.base_layer.bias.requires_grad_(train_base)

            x_ref = torch.randn(3, 5, 32, dtype=torch.float32, requires_grad=True)
            x_got = x_ref.detach().clone().requires_grad_(True)
            grad_out = torch.randn(3, 5, 48, dtype=torch.float32)

            y_ref = UPSTREAM_PEFT_LORA_LINEAR_FORWARD(mod, x_ref)
            (y_ref * grad_out).sum().backward()
            ref_grads = {
                "x": x_ref.grad.clone(),
                "a": mod.lora_A["default"].weight.grad.clone(),
                "b": mod.lora_B["default"].weight.grad.clone(),
                "w": mod.base_layer.weight.grad.clone() if train_base else None,
                "bias": mod.base_layer.bias.grad.clone() if (has_bias and train_base) else None,
            }
            mod.zero_grad(set_to_none=True)

            y_got = _FusedPeftLoraLinearIdentityFn.apply(
                x_got,
                mod.base_layer.weight,
                mod.base_layer.bias,
                mod.lora_A["default"].weight,
                mod.lora_B["default"].weight,
                float(mod.scaling["default"]),
            )
            (y_got * grad_out).sum().backward()

            torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(x_got.grad, ref_grads["x"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(mod.lora_A["default"].weight.grad, ref_grads["a"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(mod.lora_B["default"].weight.grad, ref_grads["b"], rtol=1e-5, atol=1e-5)
            if train_base:
                torch.testing.assert_close(mod.base_layer.weight.grad, ref_grads["w"], rtol=1e-5, atol=1e-5)
            if has_bias and train_base:
                torch.testing.assert_close(mod.base_layer.bias.grad, ref_grads["bias"], rtol=1e-5, atol=1e-5)

    mod_drop = _make_lora_linear(bias=False, lora_dropout=0.25, dtype=torch.float32)
    mod_drop.train()
    x_ref = torch.randn(4, 7, 32, dtype=torch.float32, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(4, 7, 48, dtype=torch.float32)

    torch.manual_seed(99)
    y_ref = UPSTREAM_PEFT_LORA_LINEAR_FORWARD(mod_drop, x_ref)
    (y_ref * grad_out).sum().backward()
    ref_dx = x_ref.grad.clone()
    ref_da = mod_drop.lora_A["default"].weight.grad.clone()
    ref_db = mod_drop.lora_B["default"].weight.grad.clone()
    mod_drop.zero_grad(set_to_none=True)

    torch.manual_seed(99)
    x_dropped = mod_drop.lora_dropout["default"](x_got)
    y_got = _FusedPeftLoraLinearDropoutFn.apply(
        x_got,
        x_dropped,
        mod_drop.base_layer.weight,
        mod_drop.base_layer.bias,
        mod_drop.lora_A["default"].weight,
        mod_drop.lora_B["default"].weight,
        float(mod_drop.scaling["default"]),
    )
    (y_got * grad_out).sum().backward()
    torch.testing.assert_close(y_got, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, ref_dx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mod_drop.lora_A["default"].weight.grad, ref_da, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mod_drop.lora_B["default"].weight.grad, ref_db, rtol=1e-5, atol=1e-5)


def test_resolve_fusable_adapter_guards(monkeypatch):
    mod = _make_lora_linear(dtype=torch.bfloat16)
    x_cpu = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    assert _resolve_fusable_adapter(mod, x_cpu, (), {}) is None

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert _resolve_fusable_adapter(mod, x_cpu, (), {}) == "default"

    monkeypatch.setenv("HALO_FUSED_PEFT_LORA", "0")
    assert _resolve_fusable_adapter(mod, x_cpu, (), {}) is None
    monkeypatch.setenv("HALO_FUSED_PEFT_LORA", "1")

    # fp32 input against bf16 weights falls back cleanly to upstream's _cast_input_dtype
    assert _resolve_fusable_adapter(mod, x_cpu.float(), (), {}) is None

    # CudaLike subclass falls back because type(x) is not torch.Tensor
    x_sub = x_cpu.as_subclass(CudaLike)
    assert _resolve_fusable_adapter(mod, x_sub, (), {}) is None

    # Hook on lora_A disables fusion
    handle = mod.lora_A["default"].register_forward_hook(lambda m, i, o: o)
    try:
        assert _resolve_fusable_adapter(mod, x_cpu, (), {}) is None
    finally:
        handle.remove()
    assert _resolve_fusable_adapter(mod, x_cpu, (), {}) == "default"

    # DoRA disables fusion
    mod_dora = _make_lora_linear(dtype=torch.bfloat16, use_dora=True)
    assert _resolve_fusable_adapter(mod_dora, x_cpu, (), {}) is None

    # fp32 strict base layer with bf16 LoRA adapters disables fusion cleanly
    mod_fp32_base = _make_lora_linear(dtype=torch.float32)
    mod_fp32_base.lora_A["default"].to(torch.bfloat16)
    mod_fp32_base.lora_B["default"].to(torch.bfloat16)
    assert _resolve_fusable_adapter(mod_fp32_base, x_cpu, (), {}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
