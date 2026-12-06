#!/usr/bin/env python
"""Muse Glimmer Triton kernels and patched forwards match stock eager PyTorch on CUDA, forward and backward."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
import yaml
from peft import get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

from halo.configs.script_arguments import ModelArguments
from halo.env import env_pinned
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer import (
    muse_post_norm_add,
    muse_post_norm_add_pre_norm,
    muse_qk_norm_scale_rope,
    muse_rms_norm,
    muse_sigmoid_mul,
    muse_supervised_linear_softcap_ce,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    apply_muse_glimmer_patches,
    muse_glimmer_subsystems,
    warm_muse_glimmer_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
LORA_RECIPE = REPO_ROOT / "examples" / "sft" / "muse_glimmer" / "muse-glimmer-30b-ultrachat-lora.yaml"
RELEASE_HIDDEN = 6656
RELEASE_ATTN_WIDTH = 4096
RELEASE_MULT = 0.19611613513818404
RELEASE_SOFTCAP = 20.0


def _check_centered_rms_norm(dtype: torch.dtype, eps: float, train_weight: bool, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(11)
    for n_rows in (1, 17, 513):
        x0 = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)
        if eps <= 1e-8 and n_rows > 1:
            # Exercise the near-zero post-sublayer residual regime on post_norm_eps=1e-8.
            x0[0].mul_(1e-4)
        w0 = torch.randn((RELEASE_HIDDEN,), generator=gen, device="cuda", dtype=dtype) * 0.1
        dy = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)

        ref_mod = mg.MuseGlimmerTextCenteredRMSNorm(RELEASE_HIDDEN, eps=eps).to(device="cuda", dtype=dtype)
        with torch.no_grad():
            ref_mod.weight.copy_(w0)
        ref_mod.weight.requires_grad_(train_weight)
        x_ref = x0.clone().requires_grad_(True)
        y_ref = UPSTREAM_CENTERED_RMS_NORM_FORWARD(ref_mod, x_ref)
        y_ref.backward(dy)

        x_f = x0.clone().requires_grad_(True)
        w_f = w0.clone().requires_grad_(train_weight)
        y_f = muse_rms_norm(x_f, w_f, eps, offset=1.0)
        y_f.backward(dy)

        assert max_abs_rel_err(y_f, y_ref) < tol
        assert max_abs_rel_err(x_f.grad, x_ref.grad) < tol
        if train_weight:
            assert w_f.grad is not None and ref_mod.weight.grad is not None
            assert max_abs_rel_err(w_f.grad, ref_mod.weight.grad) < tol


def _check_sandwich_post_norm_add(dtype: torch.dtype, eps_post: float, train_weight: bool, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(19)
    for n_rows in (1, 19, 257):
        r0 = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)
        x0 = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)
        if eps_post <= 1e-8 and n_rows > 1:
            x0[0].mul_(1e-4)
        w_post0 = torch.randn((RELEASE_HIDDEN,), generator=gen, device="cuda", dtype=dtype) * 0.1
        w_pre0 = torch.randn((RELEASE_HIDDEN,), generator=gen, device="cuda", dtype=dtype) * 0.1
        dh = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)
        dy = torch.randn((n_rows, RELEASE_HIDDEN), generator=gen, device="cuda", dtype=dtype)

        post_mod = mg.MuseGlimmerTextCenteredRMSNorm(RELEASE_HIDDEN, eps=eps_post).to(device="cuda", dtype=dtype)
        pre_mod = mg.MuseGlimmerTextCenteredRMSNorm(RELEASE_HIDDEN, eps=1e-5).to(device="cuda", dtype=dtype)
        with torch.no_grad():
            post_mod.weight.copy_(w_post0)
            pre_mod.weight.copy_(w_pre0)
        post_mod.weight.requires_grad_(train_weight)
        pre_mod.weight.requires_grad_(train_weight)

        r_ref = r0.clone().requires_grad_(True)
        x_ref = x0.clone().requires_grad_(True)
        h_ref = r_ref + UPSTREAM_CENTERED_RMS_NORM_FORWARD(post_mod, x_ref)
        y_ref = UPSTREAM_CENTERED_RMS_NORM_FORWARD(pre_mod, h_ref)
        torch.autograd.backward((h_ref, y_ref), (dh, dy))

        r_f = r0.clone().requires_grad_(True)
        x_f = x0.clone().requires_grad_(True)
        wp_f = w_post0.clone().requires_grad_(train_weight)
        wq_f = w_pre0.clone().requires_grad_(train_weight)
        h_f, y_f = muse_post_norm_add_pre_norm(r_f, x_f, wp_f, wq_f, eps_post, 1e-5)
        torch.autograd.backward((h_f, y_f), (dh, dy))

        if dtype in (torch.bfloat16, torch.float16):
            with torch.no_grad():
                h_r1 = r0 + muse_rms_norm(x0, w_post0, eps_post, offset=1.0)
                y_r1 = muse_rms_norm(h_r1, w_pre0, 1e-5, offset=1.0)
            assert torch.equal(h_f, h_r1)
            assert torch.equal(y_f, y_r1)
        assert max_abs_rel_err(h_f, h_ref) < tol
        assert max_abs_rel_err(y_f, y_ref) < tol
        assert max_abs_rel_err(r_f.grad, r_ref.grad) < tol
        assert max_abs_rel_err(x_f.grad, x_ref.grad) < tol
        if train_weight:
            assert wp_f.grad is not None and post_mod.weight.grad is not None
            assert wq_f.grad is not None and pre_mod.weight.grad is not None
            assert max_abs_rel_err(wp_f.grad, post_mod.weight.grad) < tol
            assert max_abs_rel_err(wq_f.grad, pre_mod.weight.grad) < tol

        # Also test standalone post-FFN residual sandwich norm.
        post_mod.zero_grad(set_to_none=True)
        r2_ref = r0.clone().requires_grad_(True)
        x2_ref = x0.clone().requires_grad_(True)
        o_ref = r2_ref + UPSTREAM_CENTERED_RMS_NORM_FORWARD(post_mod, x2_ref)
        o_ref.backward(dy)

        r2_f = r0.clone().requires_grad_(True)
        x2_f = x0.clone().requires_grad_(True)
        wp2_f = w_post0.clone().requires_grad_(train_weight)
        o_f = muse_post_norm_add(r2_f, x2_f, wp2_f, eps_post)
        o_f.backward(dy)

        if dtype in (torch.bfloat16, torch.float16):
            with torch.no_grad():
                o_r1 = r0 + muse_rms_norm(x0, w_post0, eps_post, offset=1.0)
            assert torch.equal(o_f, o_r1)
        assert max_abs_rel_err(o_f, o_ref) < tol
        assert torch.equal(r2_f.grad, r2_ref.grad)
        assert max_abs_rel_err(x2_f.grad, x2_ref.grad) < tol
        if train_weight:
            assert wp2_f.grad is not None and post_mod.weight.grad is not None
            assert max_abs_rel_err(wp2_f.grad, post_mod.weight.grad) < tol


def _check_unweighted_and_weighted_rms_norm(dtype: torch.dtype, tol: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(23)
    for dim, with_scale in ((RELEASE_HIDDEN, False), (RELEASE_HIDDEN, True), (128, False)):
        x0 = torch.randn((65, dim), generator=gen, device="cuda", dtype=dtype)
        dy = torch.randn((65, dim), generator=gen, device="cuda", dtype=dtype)
        ref_mod = mg.MuseGlimmerRMSNorm(dim=dim, eps=1e-5, with_scale=with_scale).to(device="cuda", dtype=dtype)
        if with_scale:
            with torch.no_grad():
                ref_mod.weight.copy_(torch.randn((dim,), generator=gen, device="cuda", dtype=dtype))
        x_ref = x0.clone().requires_grad_(True)
        y_ref = UPSTREAM_RMS_NORM_FORWARD(ref_mod, x_ref)
        y_ref.backward(dy)

        x_f = x0.clone().requires_grad_(True)
        w_f = ref_mod.weight.detach().clone().requires_grad_(True) if with_scale else None
        y_f = muse_rms_norm(x_f, w_f, 1e-5, offset=0.0)
        y_f.backward(dy)

        assert max_abs_rel_err(y_f, y_ref) < tol
        assert max_abs_rel_err(x_f.grad, x_ref.grad) < tol
        if with_scale:
            assert w_f is not None and w_f.grad is not None and ref_mod.weight.grad is not None
            assert max_abs_rel_err(w_f.grad, ref_mod.weight.grad) < tol


def _check_qk_norm_scale_rope(dtype: torch.dtype, has_rope: bool, broadcast_cos: bool, strided_grad: bool) -> None:
    gen = torch.Generator(device="cuda").manual_seed(37)
    batch, seq_len, n_q, n_kv, head_dim = 4, 33, 32, 2, 128
    q0 = torch.randn((batch, seq_len, n_q, head_dim), generator=gen, device="cuda", dtype=dtype)
    k0 = torch.randn((batch, seq_len, n_kv, head_dim), generator=gen, device="cuda", dtype=dtype)
    cos_b = 1 if broadcast_cos else batch
    cos = torch.randn((cos_b, seq_len, head_dim), generator=gen, device="cuda", dtype=dtype) if has_rope else None
    sin = torch.randn((cos_b, seq_len, head_dim), generator=gen, device="cuda", dtype=dtype) if has_rope else None

    if strided_grad:
        # Non-contiguous [B, H, S, D] -> transpose(1, 2) view, matching SDPA/eager backward layout.
        gq_base = torch.randn((batch, n_q, seq_len, head_dim), generator=gen, device="cuda", dtype=dtype)
        gk_base = torch.randn((batch, n_kv, seq_len, head_dim), generator=gen, device="cuda", dtype=dtype)
        dq_bhsd, dk_bhsd = gq_base, gk_base
    else:
        gq_base = torch.randn((batch, seq_len, n_q, head_dim), generator=gen, device="cuda", dtype=dtype)
        gk_base = torch.randn((batch, seq_len, n_kv, head_dim), generator=gen, device="cuda", dtype=dtype)
        dq_bhsd, dk_bhsd = gq_base.transpose(1, 2), gk_base.transpose(1, 2)

    norm = mg.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False).to(device="cuda", dtype=dtype)
    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    qt = UPSTREAM_RMS_NORM_FORWARD(norm, q_ref.transpose(1, 2)) * 3.87
    kt = UPSTREAM_RMS_NORM_FORWARD(norm, k_ref.transpose(1, 2))
    if has_rope:
        assert cos is not None and sin is not None
        qt, kt = mg.apply_rotary_pos_emb(qt, kt, cos, sin)
    torch.autograd.backward((qt, kt), (dq_bhsd, dk_bhsd))

    q_f = q0.clone().requires_grad_(True)
    k_f = k0.clone().requires_grad_(True)
    qo, ko = muse_qk_norm_scale_rope(q_f, k_f, cos, sin, 1e-5, 3.87)
    torch.autograd.backward((qo.transpose(1, 2), ko.transpose(1, 2)), (dq_bhsd, dk_bhsd))

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    if dtype == torch.bfloat16:
        assert max_abs_rel_err(qo.transpose(1, 2), qt) < 1e-2
        assert max_abs_rel_err(ko.transpose(1, 2), kt) < 1e-2
    else:
        assert max_abs_rel_err(qo.transpose(1, 2), qt) < tol
        assert max_abs_rel_err(ko.transpose(1, 2), kt) < tol
    assert max_abs_rel_err(q_f.grad, q_ref.grad) < tol
    assert max_abs_rel_err(k_f.grad, k_ref.grad) < tol


def _check_sigmoid_mul(dtype: torch.dtype) -> None:
    gen = torch.Generator(device="cuda").manual_seed(53)
    for n_rows in (1, 333, 2048):
        a0 = torch.randn((n_rows, RELEASE_ATTN_WIDTH), generator=gen, device="cuda", dtype=dtype) * 2.0
        g0 = torch.randn((n_rows, RELEASE_ATTN_WIDTH), generator=gen, device="cuda", dtype=dtype) * 3.0
        dy = torch.randn((n_rows, RELEASE_ATTN_WIDTH), generator=gen, device="cuda", dtype=dtype)

        a_ref = a0.clone().requires_grad_(True)
        g_ref = g0.clone().requires_grad_(True)
        y_ref = a_ref * torch.sigmoid(g_ref)
        y_ref.backward(dy)

        a_f = a0.clone().requires_grad_(True)
        g_f = g0.clone().requires_grad_(True)
        y_f = muse_sigmoid_mul(a_f, g_f)
        y_f.backward(dy)

        if dtype == torch.bfloat16:
            assert torch.equal(y_f, y_ref)
            assert torch.equal(a_f.grad, a_ref.grad)
            assert max_abs_rel_err(g_f.grad, g_ref.grad) < 1e-2
        else:
            tol = 1e-5 if dtype == torch.float32 else 1e-2
            assert max_abs_rel_err(y_f, y_ref) < tol
            assert max_abs_rel_err(a_f.grad, a_ref.grad) < tol
            assert max_abs_rel_err(g_f.grad, g_ref.grad) < tol


def _check_supervised_softcap_ce(vocab_size: int, hidden_dim: int, n_rows: int, train_weight: bool) -> None:
    gen = torch.Generator(device="cuda").manual_seed(71 + vocab_size)
    dtype = torch.bfloat16
    h0 = torch.randn((n_rows, hidden_dim), generator=gen, device="cuda", dtype=dtype) * 1.5
    w0 = torch.randn((vocab_size, hidden_dim), generator=gen, device="cuda", dtype=dtype) * 0.05
    targets = torch.randint(0, vocab_size, (n_rows,), generator=gen, device="cuda")
    denom = torch.tensor(float(n_rows), device="cuda", dtype=torch.float32)

    # Eager reference in chunks over raw F.linear -> * mult -> / cap -> tanh -> * cap -> fp32 CE
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(train_weight)
    raw = F.linear(h_ref, w_ref)
    capped = torch.tanh((raw * RELEASE_MULT) / RELEASE_SOFTCAP) * RELEASE_SOFTCAP
    loss_ref = F.cross_entropy(capped.float(), targets, reduction="sum") / denom
    acc_ref = (capped.detach().argmax(dim=-1) == targets).float().mean()
    (loss_ref * 1.75).backward()

    h_f = h0.clone().requires_grad_(True)
    w_f = w0.clone().requires_grad_(train_weight)
    loss_f, acc_f = muse_supervised_linear_softcap_ce(
        h_f,
        w_f,
        None,
        targets,
        denom,
        output_multiplier=RELEASE_MULT,
        softcap=RELEASE_SOFTCAP,
        chunk_rows=2048,
    )
    (loss_f * 1.75).backward()

    assert abs(float(loss_f.detach()) - float(loss_ref.detach())) < 1e-5, (float(loss_f), float(loss_ref))
    assert torch.equal(acc_f, acc_ref)
    assert max_abs_rel_err(h_f.grad, h_ref.grad) < 1e-2
    if train_weight:
        assert w_f.grad is not None and w_ref.grad is not None
        assert max_abs_rel_err(w_f.grad, w_ref.grad) < 2e-2


def _check_end_to_end_tiny_lora_parity() -> None:
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    stock = tiny_family_model(FAMILY, overrides={"head_dim": 64}).to(device="cuda", dtype=torch.bfloat16)
    apply_family_patches(stock.config, "flash_attention_2")
    finalize_loaded_model(stock)

    targets = yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"]
    run_args = ModelArguments(
        model_name_or_path="tiny",
        use_peft=True,
        lora_r=8,
        lora_alpha=16,
        lora_target_modules=targets,
    )
    fused_model = get_peft_model(copy.deepcopy(stock), build_peft_config(stock, run_args)).train()
    for p in fused_model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    fused_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    warm_muse_glimmer_kernels(fused_model)

    eager_model = copy.deepcopy(fused_model).train()
    eager_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    vocab = stock.config.text_config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(99)
    ids = torch.randint(0, vocab, (2, 64), generator=gen, device="cuda")
    labels = ids.clone()
    labels[:, :24] = LABEL_IGNORE_INDEX

    with env_pinned("HALO_MUSE_GLIMMER_KERNELS", "0"), env_pinned("HALO_FUSED_PEFT_LORA", "0"):
        torch.cuda.manual_seed(777)
        ref_out = eager_model(input_ids=ids, labels=labels, use_cache=False)
        ref_out.loss.backward()

    torch.cuda.manual_seed(777)
    fused_out = fused_model(input_ids=ids, labels=labels, use_cache=False)
    assert fused_out.logits is None
    assert getattr(fused_out, "token_accuracy", None) is not None
    fused_out.loss.backward()

    loss_diff = abs(float(fused_out.loss.detach()) - float(ref_out.loss.detach()))
    assert loss_diff < 5e-3, f"loss diff {loss_diff} ({float(fused_out.loss)} vs {float(ref_out.loss)})"

    ref_grads = {
        name: p.grad.detach().float()
        for name, p in eager_model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    fused_grads = {
        name: p.grad.detach().float()
        for name, p in fused_model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    assert set(ref_grads) == set(fused_grads) and len(fused_grads) > 0
    ref_norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in ref_grads.values()])).item()
    fused_norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in fused_grads.values()])).item()
    rel_norm_diff = abs(fused_norm - ref_norm) / max(ref_norm, 1e-8)
    assert rel_norm_diff < 0.02, f"grad_norm {fused_norm:.6f} vs {ref_norm:.6f} (rel={rel_norm_diff:.4%})"

    # Verify individual subsystem toggles all execute cleanly on the same loaded model.
    for key in ("head", "rms_norm", "sandwich_norm", "qk_rope", "mlp_glu", "attn_gate"):
        fused_model.zero_grad(set_to_none=True)
        torch.cuda.manual_seed(777)
        with muse_glimmer_subsystems(**{key: False}):
            sub_out = fused_model(input_ids=ids, labels=labels, use_cache=False)
            sub_out.loss.backward()
        assert abs(float(sub_out.loss.detach()) - float(ref_out.loss.detach())) < 5e-3


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels")
def run(ctx):
    torch.cuda.set_device(ctx.device)
    checks: dict[str, bool] = {}

    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
        for eps in (1e-5, 1e-8):
            for train_w in (False, True):
                record_check(
                    checks,
                    f"centered_rms_norm[{dtype}-eps={eps}-dw={train_w}]",
                    lambda dt=dtype, e=eps, tw=train_w, t=tol: _check_centered_rms_norm(dt, e, tw, t),
                )
                record_check(
                    checks,
                    f"sandwich_post_norm_add[{dtype}-eps={eps}-dw={train_w}]",
                    lambda dt=dtype, e=eps, tw=train_w, t=tol: _check_sandwich_post_norm_add(dt, e, tw, t),
                )
        record_check(
            checks,
            f"unweighted_and_weighted_rms_norm[{dtype}]",
            lambda dt=dtype, t=tol: _check_unweighted_and_weighted_rms_norm(dt, t),
        )
        for has_rope in (True, False):
            for bcast in ((True, False) if has_rope else (False,)):
                for strided in (False, True):
                    record_check(
                        checks,
                        f"qk_norm_scale_rope[{dtype}-rope={has_rope}-bcast={bcast}-strided={strided}]",
                        lambda dt=dtype, hr=has_rope, bc=bcast, st=strided: _check_qk_norm_scale_rope(dt, hr, bc, st),
                    )
        record_check(checks, f"sigmoid_mul[{dtype}]", lambda dt=dtype: _check_sigmoid_mul(dt))

    record_check(
        checks,
        "supervised_softcap_ce[v202048-lora-multichunk]",
        lambda: _check_supervised_softcap_ce(202048, 512, 2305, False),
    )
    record_check(
        checks,
        "supervised_softcap_ce[v4096-fullft-multichunk]",
        lambda: _check_supervised_softcap_ce(4096, 512, 4300, True),
    )
    record_check(checks, "end_to_end_tiny_lora_parity", _check_end_to_end_tiny_lora_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
