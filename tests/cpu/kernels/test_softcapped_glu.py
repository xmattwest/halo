#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU (``GluCombine.softcapped_silu``): ``gate_cap * tanh(gate / gate_cap) *
sigmoid(gate) * up_cap * tanh(up / up_cap)``, with ``sigmoid`` reading raw ``gate`` rather than softcapped ``gate``,
latched into both ``EPInkling2MoELayer`` and ``EPInkling2LoopMoELayer``."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_silu_mul, softcapped_silu_mul_eager
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.parallelism import single_process_ep_config

GATE_CAP, UP_CAP = 4.0, 25.0


def _grid(dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.tensor(
        [-50.0, -UP_CAP, -10.0, -GATE_CAP, -1.0, -1e-4, 0.0, 1e-4, 1.0, GATE_CAP, 10.0, UP_CAP, 50.0],
        dtype=dtype,
    )
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _softcapped_kernel_math(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    dout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent algebraic copy of ``_softcapped_silu_terms`` in ``halo/kernels/fused_glu.py``."""
    gate, up, dout = gate.double(), up.double(), dout.double()
    tg = torch.tanh(gate / gate_softcap)
    s = torch.sigmoid(gate)
    tu = torch.tanh(up / up_softcap)
    gate_act = gate_softcap * tg * s
    up_act = up_softcap * tu
    dgate_act = s * (1.0 - tg * tg) + gate_softcap * tg * s * (1.0 - s)
    return gate_act * up_act, dout * up_act * dgate_act, dout * gate_act * (1.0 - tu * tu)


class _RecordedKernel:
    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        self.calls.append(combine)
        g, u = gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor)
        out = _softcapped_kernel_math(g, u, combine.gate_softcap, combine.up_softcap, torch.ones_like(g))[0]
        return out.to(g.dtype)


class _RecordedPackedKernel(_RecordedKernel):
    def apply(self, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        self.calls.append(combine)
        gate, up = gate_up.as_subclass(torch.Tensor).chunk(2, dim=-1)
        out = _softcapped_kernel_math(gate, up, combine.gate_softcap, combine.up_softcap, torch.ones_like(gate))[0]
        return out.to(gate.dtype)


def test_kernel_derivative_formula_matches_fp64_autograd():
    gate, up = _grid(torch.float64)
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64)
    rg, ru = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    ref = torch.tanh(rg / GATE_CAP) * GATE_CAP * torch.sigmoid(rg) * torch.tanh(ru / UP_CAP) * UP_CAP
    (ref * dout).sum().backward()

    out, dg, du = _softcapped_kernel_math(gate, up, GATE_CAP, UP_CAP, dout)
    torch.testing.assert_close(out, ref.detach(), rtol=0, atol=1e-12)
    torch.testing.assert_close(dg, rg.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(du, ru.grad, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("cls", "cfg_cls", "cfg_dict"),
    [
        (Inkling2SoftcappedSwiGLU, Inkling2TextConfig, TINY_INKLING2_TEXT),
        (Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig, TINY_INKLING2_LOOP_TEXT),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_eager_and_kernel_math_reproduce_upstream_softcapped_swiglu_and_gradients(cls, cfg_cls, cfg_dict, dtype):
    config = cfg_cls(**cfg_dict)
    act = cls(config)
    gate, up = _grid(dtype)
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=dtype)

    ref_gate = gate.clone().requires_grad_(True)
    ref_up = up.clone().requires_grad_(True)
    ref_out = (
        act.forward.__wrapped__(act, ref_gate, ref_up)
        if hasattr(act.forward, "__wrapped__")
        else act(ref_gate, ref_up)
    )
    (ref_out * dout).sum().backward()

    eager_out = softcapped_silu_mul_eager(gate, up, config.mlp_gate_softcap, config.mlp_up_softcap)
    torch.testing.assert_close(eager_out, ref_out.detach(), rtol=0, atol=0)

    kern_out, kern_dgate, kern_dup = _softcapped_kernel_math(
        gate, up, config.mlp_gate_softcap, config.mlp_up_softcap, dout
    )
    tol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(kern_out.to(dtype), ref_out.detach(), rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(kern_dgate.to(dtype), ref_gate.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(kern_dup.to(dtype), ref_up.grad, rtol=tol[0], atol=tol[1])


def test_sigmoid_reads_raw_gate_and_probe_rejects_softcapped_sigmoid():
    """Softcapping ``gate`` inside ``sigmoid`` changes the saturation curve above ``gate_softcap``."""

    class _Softcapmod(nn.Module):
        def __init__(self, cap: float):
            super().__init__()
            self.softcap = cap

    class _WrongSigmoidSwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = _Softcapmod(GATE_CAP)
            self.up_softcap = _Softcapmod(UP_CAP)

        def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            g = torch.tanh(gate.float() / GATE_CAP) * GATE_CAP
            u = torch.tanh(up.float() / UP_CAP) * UP_CAP
            return (g * torch.sigmoid(g) * u).to(gate.dtype)

    gate = torch.tensor([8.0], dtype=torch.float32)
    up = torch.tensor([5.0], dtype=torch.float32)
    wrong = _WrongSigmoidSwiGLU()
    assert (wrong(gate, up) - softcapped_silu_mul_eager(gate, up, GATE_CAP, UP_CAP)).abs().item() > 1e-2
    assert resolve_softcapped_silu_mul(wrong) is None
    assert resolve_softcapped_silu_mul("not-a-module") is None


def test_combine_plumbs_softcaps_through_separate_and_packed_cuda_paths(monkeypatch):
    separate, packed = _RecordedKernel(), _RecordedPackedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)

    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    assert combine.name == "softcapped_silu"
    assert combine.activation == fused_glu._SOFTCAPPED_SILU

    gate, up = torch.randn(11, 16, dtype=torch.bfloat16), torch.randn(11, 16, dtype=torch.bfloat16)
    expected = softcapped_silu_mul_eager(gate, up, GATE_CAP, UP_CAP)
    got_sep = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    got_pack = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))

    assert separate.calls == [combine] and packed.calls == [combine]
    torch.testing.assert_close(got_sep, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_pack, got_sep, rtol=0, atol=0)

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    separate.calls.clear()
    eager_cuda = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    assert separate.calls == []
    torch.testing.assert_close(eager_cuda.as_subclass(torch.Tensor), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("ep_cls", "block_cls", "cfg_cls", "cfg_dict"),
    [
        (EPInkling2MoELayer, Inkling2SparseMoeBlock, Inkling2TextConfig, TINY_INKLING2_TEXT),
        (EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig, TINY_INKLING2_LOOP_TEXT),
    ],
)
def test_ep_inkling2_layers_latch_softcapped_silu_and_route_packed_combine(
    ep_cls, block_cls, cfg_cls, cfg_dict, monkeypatch
):
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    config = cfg_cls(**cfg_dict)
    block = block_cls(config)
    for param in block.parameters():
        nn.init.normal_(param, std=0.02)
    expected_combine = GluCombine.softcapped_silu(config.mlp_gate_softcap, config.mlp_up_softcap)
    assert resolve_softcapped_silu_mul(block.experts.act_fn) == expected_combine

    layer = ep_cls(block, single_process_ep_config(config.n_routed_experts)).cpu()
    assert layer._fused_glu_mul == expected_combine
    assert layer._glu_combine_name() == "softcapped_silu"

    packed_calls: list[GluCombine] = []
    real_packed = GluCombine.packed
    monkeypatch.setattr(GluCombine, "packed", lambda self, gu: packed_calls.append(self) or real_packed(self, gu))
    width = config.moe_intermediate_size
    gate_up = torch.randn(9, 2 * width, dtype=torch.bfloat16)
    got = layer._glu_combine_packed(gate_up)
    want = softcapped_silu_mul_eager(gate_up[:, :width], gate_up[:, width:], GATE_CAP, UP_CAP)
    assert packed_calls == [expected_combine]
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    assert layer._glu_combine_name() == "eager"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
