#!/usr/bin/env python
"""Fused CUDA PEFT ``lora.Linear`` autograd path matches stock PEFT forward, backward, Philox dropout RNG, and GC."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint

from halo.env import env_pinned
from halo.kernels.peft_lora import (
    apply_peft_lora_patches,
    fused_peft_lora_linear,
    try_fused_packed_dual_peft_lora_linear,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err


class _ToyBlock(nn.Module):
    def __init__(self, d_in: int = 512, d_mid: int = 1024, bias: bool = False):
        super().__init__()
        self.proj1 = nn.Linear(d_in, d_mid, bias=bias)
        self.proj2 = nn.Linear(d_mid, d_in, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj2(torch.nn.functional.silu(self.proj1(x)))


def _check_direct_fn_parity(dtype: torch.dtype, dropout_p: float, has_bias: bool, zero_b: bool) -> None:
    gen = torch.Generator(device="cuda").manual_seed(17 + int(dropout_p * 100))
    batch, seq_len, in_dim, out_dim, rank = 3, 65, 640, 1280, 64
    scaling = 2.0
    x0 = torch.randn((batch, seq_len, in_dim), generator=gen, device="cuda", dtype=dtype)
    w_base0 = torch.randn((out_dim, in_dim), generator=gen, device="cuda", dtype=dtype) * 0.05
    b_base0 = torch.randn((out_dim,), generator=gen, device="cuda", dtype=dtype) * 0.02 if has_bias else None
    w_a0 = torch.randn((rank, in_dim), generator=gen, device="cuda", dtype=dtype) * 0.05
    w_b0 = (
        torch.zeros((out_dim, rank), device="cuda", dtype=dtype)
        if zero_b
        else torch.randn((out_dim, rank), generator=gen, device="cuda", dtype=dtype) * 0.05
    )
    dy = torch.randn((batch, seq_len, out_dim), generator=gen, device="cuda", dtype=dtype)

    x_ref = x0.clone().requires_grad_(True)
    wb_ref = w_base0.clone().requires_grad_(False)
    bb_ref = b_base0.clone().requires_grad_(False) if b_base0 is not None else None
    wa_ref = w_a0.clone().requires_grad_(True)
    wl_ref = w_b0.clone().requires_grad_(True)

    torch.cuda.manual_seed(4242)
    base_ref = torch.nn.functional.linear(x_ref, wb_ref, bb_ref)
    xd_ref = torch.nn.functional.dropout(x_ref, p=dropout_p, training=dropout_p > 0.0)
    y_ref = base_ref + torch.nn.functional.linear(torch.nn.functional.linear(xd_ref, wa_ref), wl_ref) * scaling
    rng_after_ref = torch.cuda.get_rng_state()
    y_ref.backward(dy)

    x_f = x0.clone().requires_grad_(True)
    wb_f = w_base0.clone().requires_grad_(False)
    bb_f = b_base0.clone().requires_grad_(False) if b_base0 is not None else None
    wa_f = w_a0.clone().requires_grad_(True)
    wl_f = w_b0.clone().requires_grad_(True)

    torch.cuda.manual_seed(4242)
    y_f = fused_peft_lora_linear(
        x_f,
        wb_f,
        bb_f,
        wa_f,
        wl_f,
        scaling=scaling,
        dropout_p=dropout_p,
        training=dropout_p > 0.0,
    )
    rng_after_f = torch.cuda.get_rng_state()
    assert torch.equal(rng_after_f, rng_after_ref), "Philox RNG state diverged!"
    y_f.backward(dy)

    if zero_b:
        assert torch.equal(y_f, y_ref)
        assert torch.equal(x_f.grad, x_ref.grad)
        assert torch.equal(wa_f.grad, wa_ref.grad)
        assert max_abs_rel_err(wl_f.grad, wl_ref.grad) < 1e-2
    else:
        tol = 1.5e-2 if dtype == torch.bfloat16 else 5e-3
        assert max_abs_rel_err(y_f, y_ref) < tol
        assert max_abs_rel_err(x_f.grad, x_ref.grad) < tol
        assert max_abs_rel_err(wa_f.grad, wa_ref.grad) < tol
        assert max_abs_rel_err(wl_f.grad, wl_ref.grad) < tol


def _check_peft_patched_with_non_reentrant_gc(dropout_p: float) -> None:
    apply_peft_lora_patches()
    torch.manual_seed(91)
    base = _ToyBlock(512, 1536, bias=False).to(device="cuda", dtype=torch.bfloat16)
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=dropout_p, target_modules=["proj1", "proj2"])
    fused_m = get_peft_model(copy.deepcopy(base), cfg).train()
    for p in fused_m.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    # Give lora_B non-zero values to exercise full forward+backward scaling & dx accumulation under GC.
    gen = torch.Generator(device="cuda").manual_seed(313)
    with torch.no_grad():
        for name, p in fused_m.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02)
    ref_m = copy.deepcopy(fused_m).train()

    x0 = torch.randn((2, 128, 512), generator=gen, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((2, 128, 512), generator=gen, device="cuda", dtype=torch.bfloat16)

    with env_pinned("HALO_FUSED_PEFT_LORA", "0"):
        x_ref = x0.clone().requires_grad_(True)
        torch.cuda.manual_seed(8080)
        out_ref = checkpoint(ref_m, x_ref, use_reentrant=False)
        out_ref.backward(dy)

    x_f = x0.clone().requires_grad_(True)
    torch.cuda.manual_seed(8080)
    out_f = checkpoint(fused_m, x_f, use_reentrant=False)
    out_f.backward(dy)

    assert max_abs_rel_err(out_f, out_ref) < 1.5e-2
    assert max_abs_rel_err(x_f.grad, x_ref.grad) < 1.5e-2
    ref_params = dict(ref_m.named_parameters())
    for name, p in fused_m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and ref_params[name].grad is not None
            assert max_abs_rel_err(p.grad, ref_params[name].grad) < 1.5e-2, name


class _DualProjOwner(nn.Module):
    def __init__(self, d_in: int = 512, d_out: int = 1024):
        super().__init__()
        self.gate_proj = nn.Linear(d_in, d_out, bias=False)
        self.up_proj = nn.Linear(d_in, d_out, bias=False)


def _check_packed_dual_lora_parity(dtype: torch.dtype, dropout_p: float = 0.0) -> None:
    apply_peft_lora_patches()
    torch.manual_seed(77)
    owner_base = _DualProjOwner(512, 1024).to(device="cuda", dtype=dtype)
    cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=dropout_p, target_modules=["gate_proj", "up_proj"])
    peft_packed = get_peft_model(copy.deepcopy(owner_base), cfg).train()
    gen = torch.Generator(device="cuda").manual_seed(515)
    with torch.no_grad():
        for name, p in peft_packed.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(dtype)
                if "lora_B" in name:
                    p.copy_(torch.randn(p.shape, generator=gen, device="cuda", dtype=dtype) * 0.03)
    peft_ref = copy.deepcopy(peft_packed).train()
    mod_packed = peft_packed.base_model.model
    mod_ref = peft_ref.base_model.model

    x0 = torch.randn((2, 96, 512), generator=gen, device="cuda", dtype=dtype)
    d_gu = torch.randn((2, 96, 2048), generator=gen, device="cuda", dtype=dtype)

    x_ref = x0.clone().requires_grad_(True)
    torch.cuda.manual_seed(9191)
    gu_ref = torch.cat((mod_ref.gate_proj(x_ref), mod_ref.up_proj(x_ref)), dim=-1)
    rng_ref = torch.cuda.get_rng_state()
    gu_ref.backward(d_gu)

    x_p = x0.clone().requires_grad_(True)
    torch.cuda.manual_seed(9191)
    gu_p = try_fused_packed_dual_peft_lora_linear(x_p, mod_packed.gate_proj, mod_packed.up_proj, slab_owner=mod_packed)
    rng_p = torch.cuda.get_rng_state()
    assert torch.equal(rng_p, rng_ref), "Packed dual LoRA Philox RNG state diverged!"
    assert gu_p is not None
    slab = mod_packed._packed_dual_lora_base_slab
    assert mod_packed.gate_proj.base_layer.weight.data_ptr() == slab.data_ptr()
    assert (
        mod_packed.up_proj.base_layer.weight.data_ptr()
        == slab.data_ptr() + 1024 * 512 * slab.element_size()
    )
    gu_p.backward(d_gu)

    tol = 1.5e-2 if dtype == torch.bfloat16 else 5e-3
    assert max_abs_rel_err(gu_p, gu_ref) < tol
    assert max_abs_rel_err(x_p.grad, x_ref.grad) < tol
    ref_params = dict(peft_ref.named_parameters())
    for name, p in peft_packed.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and ref_params[name].grad is not None
            assert max_abs_rel_err(p.grad, ref_params[name].grad) < tol, name


@gpu_test_main(exact_world_size=1, prefix="peft_lora")
def run(ctx):
    torch.cuda.set_device(ctx.device)
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float16):
        for drop_p in (0.0, 0.05):
            for zero_b in (True, False):
                record_check(
                    checks,
                    f"direct[{dtype}-p={drop_p}-zeroB={zero_b}]",
                    lambda dt=dtype, dp=drop_p, zb=zero_b: _check_direct_fn_parity(dt, dp, False, zb),
                )
        record_check(
            checks,
            f"direct_with_bias[{dtype}]",
            lambda dt=dtype: _check_direct_fn_parity(dt, 0.05, True, False),
        )
    for drop_p in (0.0, 0.05):
        record_check(
            checks,
            f"peft_non_reentrant_gc[p={drop_p}]",
            lambda dp=drop_p: _check_peft_patched_with_non_reentrant_gc(dp),
        )
    for dtype in (torch.bfloat16, torch.float16):
        for drop_p in (0.0, 0.05):
            record_check(
                checks,
                f"packed_dual_lora[{dtype}-p={drop_p}]",
                lambda dt=dtype, dp=drop_p: _check_packed_dual_lora_parity(dt, dp),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
