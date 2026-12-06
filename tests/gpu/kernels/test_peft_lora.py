#!/usr/bin/env python
"""CUDA numerical parity and allocator safety checks for ``halo/kernels/peft_lora.py``."""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.kernels.peft_lora import (
    UPSTREAM_PEFT_LORA_LINEAR_FORWARD,
    apply_peft_lora_patches,
    fused_peft_lora_linear_forward,
)
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"


def _build_peft_linear(
    in_features: int,
    out_features: int,
    *,
    r: int = 32,
    lora_dropout: float = 0.0,
    bias: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 123,
):
    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(in_features, out_features, bias=bias, device=DEV, dtype=dtype)

    gen = torch.Generator(device=DEV).manual_seed(seed)
    holder = _Holder()
    with torch.no_grad():
        holder.proj.weight.normal_(mean=0.0, std=0.02, generator=gen)
        if holder.proj.bias is not None:
            holder.proj.bias.normal_(mean=0.0, std=0.02, generator=gen)
    peft_holder = get_peft_model(
        holder,
        LoraConfig(r=r, lora_alpha=64, lora_dropout=lora_dropout, target_modules=["proj"]),
    )
    mod = peft_holder.base_model.model.proj
    with torch.no_grad():
        mod.lora_A["default"].to(device=DEV, dtype=dtype)
        mod.lora_B["default"].to(device=DEV, dtype=dtype)
        mod.lora_A["default"].weight.normal_(mean=0.0, std=0.05, generator=gen)
        mod.lora_B["default"].weight.normal_(mean=0.0, std=0.05, generator=gen)
    return mod


def check_bf16_and_fp16_identity_parity() -> None:
    apply_peft_lora_patches()
    for dtype, rtol, atol in ((torch.bfloat16, 1e-2, 1e-2), (torch.float16, 2e-3, 2e-3)):
        for has_bias in (False, True):
            for x_grad in (True, False):
                mod = _build_peft_linear(2560, 4096, r=32, lora_dropout=0.0, bias=has_bias, dtype=dtype)
                gen = torch.Generator(device=DEV).manual_seed(77)
                x_ref = torch.randn((2, 512, 2560), device=DEV, dtype=dtype, generator=gen).requires_grad_(x_grad)
                x_got = x_ref.detach().clone().requires_grad_(x_grad)
                probe = torch.randn((2, 512, 4096), device=DEV, dtype=dtype, generator=gen)

                with torch.amp.autocast("cuda", dtype=dtype):
                    y_ref = UPSTREAM_PEFT_LORA_LINEAR_FORWARD(mod, x_ref)
                (y_ref.float() * probe.float()).sum().backward()
                ref_dx = x_ref.grad.clone() if x_grad else None
                ref_da = mod.lora_A["default"].weight.grad.clone()
                ref_db = mod.lora_B["default"].weight.grad.clone()
                mod.zero_grad(set_to_none=True)

                # Poison CUDA caching allocator blocks with NaNs before running fused forward+backward
                poison = [torch.full((1024, 4096), float("nan"), device=DEV, dtype=dtype) for _ in range(4)]
                del poison

                with torch.amp.autocast("cuda", dtype=dtype):
                    y_got = fused_peft_lora_linear_forward(mod, x_got)
                (y_got.float() * probe.float()).sum().backward()

                assert not torch.isnan(y_got).any()
                assert not torch.isnan(mod.lora_A["default"].weight.grad).any()
                assert not torch.isnan(mod.lora_B["default"].weight.grad).any()
                torch.testing.assert_close(y_got, y_ref, rtol=rtol, atol=atol)
                torch.testing.assert_close(mod.lora_A["default"].weight.grad, ref_da, rtol=rtol, atol=atol)
                torch.testing.assert_close(mod.lora_B["default"].weight.grad, ref_db, rtol=rtol, atol=atol)
                if x_grad:
                    assert not torch.isnan(x_got.grad).any()
                    torch.testing.assert_close(x_got.grad, ref_dx, rtol=rtol, atol=atol)


def check_dropout_rng_parity() -> None:
    apply_peft_lora_patches()
    mod = _build_peft_linear(2560, 2560, r=32, lora_dropout=0.05, bias=False, dtype=torch.bfloat16)
    mod.train()
    gen = torch.Generator(device=DEV).manual_seed(314)
    x_ref = torch.randn((1, 1024, 2560), device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    probe = torch.randn((1, 1024, 2560), device=DEV, dtype=torch.bfloat16, generator=gen)

    torch.cuda.manual_seed(2026)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = UPSTREAM_PEFT_LORA_LINEAR_FORWARD(mod, x_ref)
    (y_ref.float() * probe.float()).sum().backward()
    ref_dx = x_ref.grad.clone()
    ref_da = mod.lora_A["default"].weight.grad.clone()
    ref_db = mod.lora_B["default"].weight.grad.clone()
    mod.zero_grad(set_to_none=True)

    torch.cuda.manual_seed(2026)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_got = fused_peft_lora_linear_forward(mod, x_got)
    (y_got.float() * probe.float()).sum().backward()

    torch.testing.assert_close(y_got, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_got.grad, ref_dx, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(mod.lora_A["default"].weight.grad, ref_da, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(mod.lora_B["default"].weight.grad, ref_db, rtol=1e-2, atol=1e-2)


@gpu_test_main(exact_world_size=1, prefix="peft_lora_fused", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bf16_fp16_identity_parity", check_bf16_and_fp16_identity_parity)
    record_check(checks, "dropout_rng_parity", check_dropout_rng_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
