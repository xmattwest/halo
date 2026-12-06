#!/usr/bin/env python
"""CUDA numerical parity for Inkling-2 R3 Triton kernels: sigmoid output gating, L2Clip / ScaledL2Clip /
LogScaledL2Clip / LogScale, unweighted RMSNorm, transpose-free QKV projections, and post-linear TopKRouter."""

from __future__ import annotations

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.models.families.inkling2 import apply_inkling2_patches, inkling2_r3_subsystems
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"


def _mini_config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        hidden_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=8,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=16,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        swa_num_attention_heads=8,
        swa_num_key_value_heads=4,
        swa_head_dim=64,
        d_rel=32,
        rel_extent=64,
        sliding_window_size=64,
        n_routed_experts=128,
        num_experts_per_tok=8,
        routed_scaling_factor=2.5,
    )


def check_gated_output_projection() -> None:
    apply_inkling2_patches()
    cfg = _mini_config()
    mod = loop_modeling.Inkling2LoopGatedOutputProjection(cfg, num_heads=8, head_dim=64).to(
        device=DEV, dtype=torch.bfloat16
    )
    gen = torch.Generator(device=DEV).manual_seed(11)
    for attn_grad, hid_grad in ((True, True), (True, False)):
        mod.gate_proj.weight.requires_grad_(hid_grad)
        a_ref = torch.randn((2, 512, 512), device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(attn_grad)
        h_ref = torch.randn((2, 512, 256), device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(hid_grad)
        a_got = a_ref.detach().clone().requires_grad_(attn_grad)
        h_got = h_ref.detach().clone().requires_grad_(hid_grad)
        probe = torch.randn((2, 512, 256), device=DEV, dtype=torch.bfloat16, generator=gen)

        with inkling2_r3_subsystems(o_gate=False):
            y_ref = mod(a_ref, h_ref)
        (y_ref.float() * probe.float()).sum().backward()
        ref_da = a_ref.grad.clone()
        ref_dh = h_ref.grad.clone() if hid_grad else None
        ref_dw = mod.linear.weight.grad.clone()
        mod.zero_grad(set_to_none=True)

        y_got = mod(a_got, h_got)
        (y_got.float() * probe.float()).sum().backward()

        torch.testing.assert_close(y_got, y_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(a_got.grad, ref_da, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(mod.linear.weight.grad, ref_dw, rtol=1e-2, atol=1e-2)
        if hid_grad:
            torch.testing.assert_close(h_got.grad, ref_dh, rtol=1e-2, atol=1e-2)
        mod.zero_grad(set_to_none=True)


def check_clips_norms_and_qkv_projections() -> None:
    apply_inkling2_patches()
    cfg = _mini_config()
    gen = torch.Generator(device=DEV).manual_seed(23)

    # Test both sliding (log_scaling=False) and full (log_scaling=True) QueryProjection + KeyValueProjection + RelBias
    for log_scaling in (False, True):
        for pos_rows in (1, 2):
            pos = torch.randint(0, 4096, (pos_rows, 256), device=DEV, generator=gen, dtype=torch.long)
            q_proj = loop_modeling.Inkling2LoopQueryProjection(cfg, 8, 64, log_scaling=log_scaling).to(
                device=DEV, dtype=torch.bfloat16
            )
            with torch.no_grad():
                q_proj.norm.scale.uniform_(0.5, 3.0, generator=gen)
            for train_scale in (False, True):
                q_proj.norm.scale.requires_grad_(train_scale)
                h_ref = torch.randn((2, 256, 256), device=DEV, dtype=torch.bfloat16, generator=gen) * 4.0
                h_ref.requires_grad_(True)
                h_got = h_ref.detach().clone().requires_grad_(True)
                # Use non-contiguous transposed probe to exercise strided backward grad_out
                probe = torch.randn((2, 256, 8, 64), device=DEV, dtype=torch.bfloat16, generator=gen).transpose(1, 2)

                with inkling2_r3_subsystems(qk_rel_clip=False, qkv_transpose=False):
                    q_ref = q_proj(h_ref, pos)
                (q_ref.float() * probe.float()).sum().backward()
                ref_dh = h_ref.grad.clone()
                ref_ds = q_proj.norm.scale.grad.clone() if train_scale else None
                q_proj.zero_grad(set_to_none=True)

                q_got = q_proj(h_got, pos)
                assert q_got.is_contiguous()
                (q_got.float() * probe.float()).sum().backward()
                torch.testing.assert_close(q_got, q_ref, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(h_got.grad, ref_dh, rtol=1e-2, atol=2e-2)
                if train_scale:
                    torch.testing.assert_close(q_proj.norm.scale.grad, ref_ds, rtol=2e-2, atol=2e-2)
                q_proj.zero_grad(set_to_none=True)

            # RelativePositionBias norm (transpose_bh=False)
            rel_bias = loop_modeling.Inkling2LoopRelativePositionBias(cfg, 8, 64, log_scaling=log_scaling).to(
                device=DEV, dtype=torch.bfloat16
            )
            rel_bias.emits_compact_logits = True
            with torch.no_grad():
                rel_bias.norm.scale.uniform_(0.5, 3.0, generator=gen)
                rel_bias.proj.normal_(0.0, 0.02, generator=gen)
            rel_dist = torch.zeros((), device=DEV, dtype=torch.long).expand(256, 256)
            h_ref = (torch.randn((2, 256, 256), device=DEV, dtype=torch.bfloat16, generator=gen) * 3.0).requires_grad_(
                True
            )
            h_got = h_ref.detach().clone().requires_grad_(True)
            probe_rel = torch.randn((2, 8, 256, 64), device=DEV, dtype=torch.bfloat16, generator=gen)
            with inkling2_r3_subsystems(qk_rel_clip=False):
                rb_ref = rel_bias(h_ref, rel_dist, pos)
            (rb_ref.float() * probe_rel.float()).sum().backward()
            ref_dh = h_ref.grad.clone()
            rel_bias.zero_grad(set_to_none=True)

            rb_got = rel_bias(h_got, rel_dist, pos)
            (rb_got.float() * probe_rel.float()).sum().backward()
            torch.testing.assert_close(rb_got, rb_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(h_got.grad, ref_dh, rtol=1e-2, atol=2e-2)

    # KeyValueProjection: is_key=True (L2Clip) and is_key=False (UnweightedRMSNorm)
    for is_key in (True, False):
        kv_proj = loop_modeling.Inkling2LoopKeyValueProjection(
            cfg, 4, 64, layer_idx=0, conv_idx=0 if is_key else 1, is_key=is_key, dynamic=False
        ).to(device=DEV, dtype=torch.bfloat16)
        kv_proj.sconv.to(dtype=torch.float32)
        h_ref = (torch.randn((2, 256, 256), device=DEV, dtype=torch.bfloat16, generator=gen) * 4.0).requires_grad_(True)
        h_got = h_ref.detach().clone().requires_grad_(True)
        probe_kv = torch.randn((2, 256, 4, 64), device=DEV, dtype=torch.bfloat16, generator=gen).transpose(1, 2)

        with inkling2_r3_subsystems(qk_rel_clip=False, v_norm=False, qkv_transpose=False):
            kv_ref = kv_proj(h_ref)
        (kv_ref.float() * probe_kv.float()).sum().backward()
        ref_dh = h_ref.grad.clone()
        kv_proj.zero_grad(set_to_none=True)

        kv_got = kv_proj(h_got)
        assert kv_got.is_contiguous()
        (kv_got.float() * probe_kv.float()).sum().backward()
        torch.testing.assert_close(kv_got, kv_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(h_got.grad, ref_dh, rtol=1e-2, atol=2e-2)

    # Standalone LogScale parity
    log_mod = loop_modeling.Inkling2LoopLogScale(cfg).to(device=DEV)
    pos = torch.randint(0, 8192, (1, 128), device=DEV, generator=gen, dtype=torch.long)
    x_ref = torch.randn((2, 128, 8, 64), device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    probe_ls = torch.randn_like(x_ref)
    with inkling2_r3_subsystems(qk_rel_clip=False):
        y_ref = log_mod(x_ref, pos)
    (y_ref.float() * probe_ls.float()).sum().backward()
    y_got = log_mod(x_got, pos)
    (y_got.float() * probe_ls.float()).sum().backward()
    torch.testing.assert_close(y_got, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-2, atol=1e-2)


def check_topk_router_and_ep_routing() -> None:
    apply_inkling2_patches()
    cfg = _mini_config()
    gen = torch.Generator(device=DEV).manual_seed(41)
    router = loop_modeling.Inkling2LoopTopKRouter(cfg).to(device=DEV)
    with torch.no_grad():
        router.weight.normal_(mean=0.0, std=0.05, generator=gen)
        router.e_score_correction_bias.normal_(mean=0.0, std=0.02, generator=gen)

    x_ref = torch.randn((1024, 256), device=DEV, dtype=torch.bfloat16, generator=gen).requires_grad_(True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    probe_e = torch.randn((1024, 128), device=DEV, dtype=torch.float32, generator=gen)

    with inkling2_r3_subsystems(router_post=False):
        logits_ref, w_ref, idx_ref = router(x_ref)
    dense_ref = torch.zeros((1024, 128), device=DEV, dtype=torch.float32).scatter(1, idx_ref, w_ref)
    (dense_ref * probe_e).sum().backward()
    ref_dx = x_ref.grad.clone()
    ref_dw = router.weight.grad.clone()
    router.zero_grad(set_to_none=True)

    logits_got, w_got, idx_got = router(x_got)
    dense_got = torch.zeros((1024, 128), device=DEV, dtype=torch.float32).scatter(1, idx_got, w_got)
    (dense_got * probe_e).sum().backward()

    torch.testing.assert_close(logits_got, logits_ref, rtol=0, atol=0)
    assert torch.equal(idx_got.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    torch.testing.assert_close(dense_got, dense_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_got.grad, ref_dx, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(router.weight.grad, ref_dw, rtol=1e-5, atol=1e-5)

    # Also verify EPInkling2LoopMoELayer.route_tokens_to_experts directly on raw logits
    ep_dummy = object.__new__(EPInkling2LoopMoELayer)
    torch.nn.Module.__init__(ep_dummy)
    ep_dummy.n_group = 1
    ep_dummy.topk_group = 1
    ep_dummy.norm_topk_prob = True
    ep_dummy.top_k = 8
    ep_dummy.num_experts = 128
    ep_dummy.routed_scaling_factor = 2.5
    ep_dummy._forced_topk_indices = None
    ep_dummy.gate = router

    rl_ref = logits_ref.detach().clone().requires_grad_(True)
    rl_got = logits_ref.detach().clone().requires_grad_(True)
    with inkling2_r3_subsystems(router_post=False):
        ep_idx_ref, ep_w_ref = ep_dummy.route_tokens_to_experts(rl_ref)
    torch.zeros_like(rl_ref).scatter(1, ep_idx_ref, ep_w_ref).mul(probe_e).sum().backward()

    ep_idx_got, ep_w_got = ep_dummy.route_tokens_to_experts(rl_got)
    torch.zeros_like(rl_got).scatter(1, ep_idx_got, ep_w_got).mul(probe_e).sum().backward()
    assert torch.equal(ep_idx_got.sort(dim=-1).values, ep_idx_ref.sort(dim=-1).values)
    torch.testing.assert_close(rl_got.grad, rl_ref.grad, rtol=1e-6, atol=1e-6)


@gpu_test_main(exact_world_size=1, prefix="inkling2_r3_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "gated_output_projection", check_gated_output_projection)
    record_check(checks, "clips_norms_and_qkv_projections", check_clips_norms_and_qkv_projections)
    record_check(checks, "topk_router_and_ep_routing", check_topk_router_and_ep_routing)
    return {"checks": checks}


if __name__ == "__main__":
    run()
