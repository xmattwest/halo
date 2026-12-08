#!/usr/bin/env python
"""Muse Glimmer family optimizations: supervised-token chunked softcap cross-entropy head (``skip_logits``,
``num_items_in_batch``, masked prompt tokens, all-ignored batches, ``token_accuracy``, ``return_logits``), PEFT LoRA
and VLM image-row compatibility, ``HALO_MUSE_GLIMMER_KERNELS=0`` toggle, and tensor-subclass (``DTensor``) skip guards."""

from __future__ import annotations

import copy
import inspect

import numpy as np
import pytest
import torch
import yaml
from peft import get_peft_model
from PIL import Image

from halo.configs.script_arguments import ModelArguments
from halo.env import env_pinned
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.peft_lora import apply_peft_lora_patches, uses_fused_peft_lora
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, muse_glimmer_subsystems
from halo.models.head_transform import HeadTransform, resolve_head_transform
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.common.tiny_processors import tiny_processor

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
LORA_RECIPE = REPO_ROOT / "examples" / "sft" / "muse_glimmer" / "muse-glimmer-30b-ultrachat-lora.yaml"
TEMPLATE = (REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja").read_text()
TEMPLATE_TOKENS = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"]


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_muse_glimmer_patches()


def _tiny_model(*, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = tiny_family_model(FAMILY).float()
    assert apply_family_patches(model.config, "sdpa") == "sdpa"
    finalize_loaded_model(model)
    return model


def _sample_ids(model: torch.nn.Module, batch: int = 2, seq: int = 16) -> torch.Tensor:
    vocab = model.config.get_text_config().vocab_size
    return torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(7))


def test_patch_is_idempotent_and_exposes_skip_logits_and_head_transform():
    model = _tiny_model()
    apply_muse_glimmer_patches()
    params = inspect.signature(model.forward).parameters
    assert "skip_logits" in params
    text = model.config.text_config
    assert resolve_head_transform(model) == HeadTransform(
        logit_scale=text.output_multiplier,
        softcap=text.final_logit_softcapping,
    )


def test_skip_logits_without_labels_raises():
    model = _tiny_model().train()
    ids = _sample_ids(model)
    with pytest.raises(ValueError, match="skip_logits is True, but labels and shift_labels are None"):
        model(input_ids=ids, skip_logits=True)


@pytest.mark.parametrize(
    "num_items_mode",
    ["none", "int", "tensor"],
    ids=["mean_reduction", "int_denom", "tensor_denom"],
)
def test_supervised_softcap_head_matches_eager_logits_and_gradients(num_items_mode: str):
    base = _tiny_model().train()
    cand = copy.deepcopy(base).train()
    ids = _sample_ids(base, batch=2, seq=16)
    labels = ids.clone()
    labels[:, :6] = LABEL_IGNORE_INDEX
    labels[1, -3:] = LABEL_IGNORE_INDEX

    extra: dict[str, object] = {}
    if num_items_mode == "int":
        extra["num_items_in_batch"] = 19
    elif num_items_mode == "tensor":
        extra["num_items_in_batch"] = torch.tensor(19)

    ref_out = base(input_ids=ids, labels=labels, skip_logits=False, use_cache=False, **extra)
    opt_out = cand(input_ids=ids, labels=labels, skip_logits=True, return_token_accuracy=True, use_cache=False, **extra)

    assert ref_out.logits is not None
    assert opt_out.logits is None
    assert getattr(opt_out, "token_accuracy", None) is not None
    torch.testing.assert_close(opt_out.loss, ref_out.loss, atol=1e-6, rtol=1e-6)

    shift_logits = ref_out.logits[:, :-1, :]
    shift_targets = labels[:, 1:]
    valid = shift_targets != LABEL_IGNORE_INDEX
    expected_acc = (shift_logits.argmax(dim=-1)[valid] == shift_targets[valid]).float().mean()
    torch.testing.assert_close(opt_out.token_accuracy, expected_acc, atol=1e-6, rtol=1e-6)

    ref_out.loss.backward()
    opt_out.loss.backward()
    ref_params = dict(base.named_parameters())
    for name, param in cand.named_parameters():
        if ref_params[name].grad is None:
            assert param.grad is None, name
        else:
            torch.testing.assert_close(param.grad, ref_params[name].grad, atol=2e-6, rtol=2e-5, msg=name)


def test_all_ignored_labels_match_eager_behaviour():
    model = _tiny_model().train()
    ids = _sample_ids(model, batch=2, seq=8)
    ignored = torch.full_like(ids, LABEL_IGNORE_INDEX)
    out = model(input_ids=ids, labels=ignored, skip_logits=True, num_items_in_batch=4, use_cache=False)
    assert out.logits is None
    assert float(out.loss.detach()) == 0.0
    assert float(out.token_accuracy.detach()) == 0.0
    out.loss.backward()
    assert model.lm_head.weight.grad is not None and float(model.lm_head.weight.grad.abs().sum()) == 0.0


def test_return_logits_and_env_toggle_keep_full_logits():
    model = _tiny_model().train()
    ids = _sample_ids(model, batch=1, seq=8)
    with_logits = model(input_ids=ids, labels=ids, skip_logits=True, return_logits=True, use_cache=False)
    assert with_logits.logits is not None

    with env_pinned("HALO_MUSE_GLIMMER_KERNELS", "0"):
        eager_out = model(input_ids=ids, labels=ids, skip_logits=True, use_cache=False)
        assert eager_out.logits is not None
        torch.testing.assert_close(eager_out.logits, with_logits.logits, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(eager_out.loss, with_logits.loss, atol=1e-6, rtol=1e-6)


def test_subsystem_context_manager_restores_flags_and_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown Muse Glimmer subsystem"), muse_glimmer_subsystems(nonexistent=False):
        pass
    before = dict(muse_glimmer_family._subsystems)
    with muse_glimmer_subsystems(head=False, qk_rope=False, sandwich_norm=False):
        assert not muse_glimmer_family._subsystems["head"]
        assert not muse_glimmer_family._subsystems["qk_rope"]
        assert not muse_glimmer_family._subsystems["sandwich_norm"]
        assert muse_glimmer_family._subsystems["rms_norm"]
    assert muse_glimmer_family._subsystems == before


def test_peft_lora_patch_is_idempotent_and_respects_env_toggle():
    apply_peft_lora_patches()
    apply_peft_lora_patches()
    assert uses_fused_peft_lora()
    with env_pinned("HALO_FUSED_PEFT_LORA", "0"):
        assert not uses_fused_peft_lora()


def test_peft_lora_and_vlm_image_rows_match_stock_under_skip_logits():
    processor = tiny_processor("muse_glimmer")
    processor.chat_template = TEMPLATE
    tokenizer = processor.tokenizer
    tokenizer.add_tokens(TEMPLATE_TOKENS, special_tokens=True)
    tokenizer.bos_token, tokenizer.eos_token = "<|begin_of_text|>", "<|eot|>"

    torch.manual_seed(0)
    stock = tiny_family_model(FAMILY, tokenizer).float()
    stock.config.image_token_id = processor.image_token_id
    stock.config.video_token_id = processor.video_token_id
    apply_family_patches(stock.config, "sdpa")
    finalize_loaded_model(stock)

    targets = yaml.safe_load(LORA_RECIPE.read_text())["lora_target_modules"]
    run = ModelArguments(model_name_or_path="tiny", use_peft=True, lora_r=2, lora_alpha=4, lora_target_modules=targets)
    ref_lora = get_peft_model(copy.deepcopy(stock), build_peft_config(stock, run)).train()
    opt_lora = copy.deepcopy(ref_lora).train()

    img = Image.fromarray((np.random.RandomState(3).rand(56, 56, 3) * 255).astype("uint8"))
    text = f"<|begin_of_text|><|start|>user<|message|>{processor.image_token} Describe.<|eot|><|start|>assistant to=user<|message|>Noise.<|eot|>"
    batch = processor(text=[text], images=[[img]], return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[labels == processor.image_token_id] = LABEL_IGNORE_INDEX

    torch.manual_seed(123)
    ref_out = ref_lora(**batch, labels=labels, skip_logits=False, use_cache=False)
    ref_out.loss.backward()

    torch.manual_seed(123)
    opt_out = opt_lora(**batch, labels=labels, skip_logits=True, use_cache=False)
    assert opt_out.logits is None
    assert opt_out.image_outputs is not None
    torch.testing.assert_close(opt_out.loss, ref_out.loss, atol=1e-6, rtol=1e-6)
    opt_out.loss.backward()
    ref_grads = dict(ref_lora.named_parameters())
    lora_count = 0
    for name, param in opt_lora.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
            continue
        lora_count += 1
        assert param.grad is not None, name
        torch.testing.assert_close(param.grad, ref_grads[name].grad, atol=2e-6, rtol=2e-5, msg=name)
    assert lora_count == 14 * stock.config.text_config.num_hidden_layers


class _TensorSubclassStandIn(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, data.requires_grad)


def test_tensor_subclass_guards_reject_non_plain_tensors():
    plain = torch.randn(2, 4)
    sub = _TensorSubclassStandIn(plain)
    assert muse_glimmer_family._is_plain_tensor(plain)
    assert not muse_glimmer_family._is_plain_tensor(sub)
    plain_param = torch.nn.Parameter(plain)
    sub_param = torch.nn.Parameter(sub)
    assert muse_glimmer_family._is_plain_param(plain_param)
    assert not muse_glimmer_family._is_plain_param(sub_param)


def test_selective_gc_plan_prioritizes_reverse_full_attention_and_respects_guards():
    model = _tiny_model().train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone = model.model.language_model
    n_layers = len(backbone.layers)
    layer_types = backbone.config.layer_types
    full_rev = [i for i in reversed(range(n_layers)) if layer_types[i] == "full_attention"]
    assert full_rev, "expected at least one full_attention layer in tiny Muse Glimmer"

    probe = torch.zeros((1, 1024), dtype=torch.long)
    gib = 1024**3
    # Tight budget allowing exactly len(full_rev) un-checkpointed layers at 1k tokens (0.24 GiB/layer):
    # avail_gib = tot - 12.2 - alloc - (2.2 + 1.03 * 1) = tot - alloc - 15.43
    needed_gib = 15.43 + (len(full_rev) + 0.5) * muse_glimmer_family._SELECTIVE_GC_GIB_PER_LAYER_1K
    plan = muse_glimmer_family._build_selective_gc_plan(
        backbone,
        probe,
        total_memory_bytes=int((56.0 + needed_gib) * gib),
        allocated_bytes=int(56.0 * gib),
    )
    assert plan == frozenset(full_rev)

    # Disabling selective_gc subsystem returns None.
    with muse_glimmer_subsystems(selective_gc=False):
        assert (
            muse_glimmer_family._build_selective_gc_plan(
                backbone,
                probe,
                total_memory_bytes=int(140.0 * gib),
                allocated_bytes=int(56.0 * gib),
            )
            is None
        )

    # Active dropout budgets extra saved-mask VRAM and refuses preserve_rng_state=False checkpointing.
    drop = torch.nn.Dropout(p=0.05)
    backbone.layers[0].add_module("_test_drop", drop)
    try:
        plan_drop = muse_glimmer_family._build_selective_gc_plan(
            backbone,
            probe,
            total_memory_bytes=int((56.0 + needed_gib) * gib),
            allocated_bytes=int(56.0 * gib),
        )
        assert plan_drop is None or len(plan_drop) < len(full_rev)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False}
        )
        assert (
            muse_glimmer_family._build_selective_gc_plan(
                backbone,
                probe,
                total_memory_bytes=int(140.0 * gib),
                allocated_bytes=int(56.0 * gib),
            )
            is None
        )
    finally:
        delattr(backbone.layers[0], "_test_drop")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
