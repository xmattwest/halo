"""Muse Glimmer's fused forwards (`HALO_MUSE_GLIMMER_KERNELS`): centered, sandwich-residual, and unweighted RMSNorms,
contiguous Q/K RMSNorm with query scaling and optional RoPE, attention output sigmoid gating, dense SwiGLU, and
supervised-token chunked bf16-softcapped cross-entropy."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.muse_glimmer import (
    DEFAULT_SOFTCAP_CE_CHUNK_ROWS,
    MAX_FUSED_NORM_DIM,
    SUPPORTED_MUSE_DTYPES,
    muse_post_norm_add,
    muse_post_norm_add_pre_norm,
    muse_qk_norm_scale_rope,
    muse_rms_norm,
    muse_sigmoid_mul,
    muse_supervised_linear_softcap_ce,
    uses_muse_glimmer_kernels,
)
from halo.kernels.peft_lora import apply_peft_lora_patches, try_fused_packed_dual_peft_lora_linear
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_TEXT_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_TEXT_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_CONDITIONAL_GENERATION_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128, 256)
_ATTENTION_PARAMETERS = ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs")
_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)
_CONDITIONAL_GENERATION_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)

_subsystems: dict[str, bool] = {
    "head": True,
    "rms_norm": True,
    "sandwich_norm": True,
    "qk_rope": True,
    "mlp_glu": True,
    "packed_mlp": True,
    "attn_gate": True,
    "selective_gc": True,
}
_SELECTIVE_GC_MAX_TOKENS = 32768
_SELECTIVE_GC_SAFETY_GIB = 13.5
_SELECTIVE_GC_BASE_FIXED_GIB = 2.5
_SELECTIVE_GC_BASE_PER_1K_GIB = 1.10
_SELECTIVE_GC_GIB_PER_LAYER_1K = 0.27
_SELECTIVE_GC_DROPOUT_EXTRA_GIB_PER_LAYER_1K = 0.15
_mlp_combines: dict[int, GluCombine | None] = {}


@contextmanager
def muse_glimmer_subsystems(**overrides: bool) -> Iterator[None]:
    """Temporarily toggle individual Muse Glimmer kernel subsystems for parity bisection."""
    unknown = set(overrides) - set(_subsystems)
    if unknown:
        raise ValueError(f"Unknown Muse Glimmer subsystem(s): {sorted(unknown)}")
    previous = dict(_subsystems)
    _subsystems.update({k: bool(v) for k, v in overrides.items()})
    try:
        yield
    finally:
        _subsystems.clear()
        _subsystems.update(previous)


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_tensor(t: object) -> bool:
    """Plain ``torch.Tensor`` (rejects ``DTensor`` and other tensor subclasses without importing distributed)."""
    return type(t) is torch.Tensor


def _is_plain_cuda_tensor(t: object) -> bool:
    return _is_plain_tensor(t) and t.is_cuda and t.dtype in SUPPORTED_MUSE_DTYPES  # type: ignore[union-attr]


def _is_plain_param(p: object) -> bool:
    return type(p) is nn.Parameter and type(p.data) is torch.Tensor and (not p.numel() or bool(p.data_ptr()))


def _is_plain_cuda_param(p: object, device: torch.device) -> bool:
    return (
        _is_plain_param(p)
        and p.is_cuda  # type: ignore[union-attr]
        and p.device == device  # type: ignore[union-attr]
        and p.dtype in SUPPORTED_MUSE_DTYPES  # type: ignore[union-attr]
    )


def _resolve_mlp_combine(mlp: nn.Module) -> GluCombine | None:
    act_fn = mlp.act_fn
    key = id(act_fn)
    if key not in _mlp_combines:
        _mlp_combines[key] = resolve_fused_glu_mul(act_fn)
    return _mlp_combines[key]


def _centered_rms_norm_forward(upstream: Callable) -> Callable:
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            uses_muse_glimmer_kernels()
            and _subsystems["rms_norm"]
            and _is_plain_cuda_tensor(x)
            and x.shape[-1] <= MAX_FUSED_NORM_DIM
            and _is_plain_cuda_param(self.weight, x.device)
        ):
            return muse_rms_norm(x, self.weight, self.eps, offset=1.0)
        return upstream(self, x)

    return forward


def _rms_norm_forward(upstream: Callable) -> Callable:
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            uses_muse_glimmer_kernels()
            and _subsystems["rms_norm"]
            and _is_plain_cuda_tensor(hidden_states)
            and hidden_states.shape[-1] <= MAX_FUSED_NORM_DIM
        ):
            if self.with_scale:
                if _is_plain_cuda_param(self.weight, hidden_states.device):
                    return muse_rms_norm(hidden_states, self.weight, self.eps, offset=0.0)
            elif getattr(self, "weight", None) is None:
                return muse_rms_norm(hidden_states, None, self.eps, offset=0.0)
        return upstream(self, hidden_states)

    return forward


def _mlp_forward(upstream: Callable) -> Callable:
    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            uses_muse_glimmer_kernels()
            and _subsystems["mlp_glu"]
            and fused_glu_enabled()
            and _is_plain_cuda_tensor(x)
        ):
            combine = _resolve_mlp_combine(self)
            if combine is not None:
                if _subsystems["packed_mlp"]:
                    gu = try_fused_packed_dual_peft_lora_linear(x, self.gate_proj, self.up_proj, slab_owner=self)
                    if _is_plain_cuda_tensor(gu):
                        return self.down_proj(combine.packed(gu))  # type: ignore[arg-type]
                gate = self.gate_proj(x)
                up = self.up_proj(x)
                if _is_plain_cuda_tensor(gate) and _is_plain_cuda_tensor(up) and gate.dtype == up.dtype:
                    return self.down_proj(combine(gate, up))
                return self.down_proj(self.act_fn(gate) * up)
        return upstream(self, x)

    return forward


def _valid_rope_pair(
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    hidden_states: torch.Tensor,
    head_dim: int,
) -> bool:
    if position_embeddings is None:
        return True
    if not isinstance(position_embeddings, tuple | list) or len(position_embeddings) != 2:
        return False
    cos, sin = position_embeddings
    batch, seq_len = hidden_states.shape[:2]
    return (
        _is_plain_cuda_tensor(cos)
        and _is_plain_cuda_tensor(sin)
        and cos.device == hidden_states.device
        and sin.device == hidden_states.device
        and cos.dtype == hidden_states.dtype
        and sin.dtype == hidden_states.dtype
        and cos.dim() == 3
        and sin.shape == cos.shape
        and cos.shape[-1] == head_dim
        and cos.shape[1] == seq_len
        and cos.shape[0] in (1, batch)
    )


def _attention_forward(upstream: Callable) -> Callable:
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ):
        if not uses_muse_glimmer_kernels() or not _is_plain_cuda_tensor(hidden_states) or hidden_states.dim() != 3:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        want_qk_rope = (
            _subsystems["qk_rope"]
            and self.head_dim in _SUPPORTED_HEAD_DIMS
            and type(self.qk_norm) is modeling_muse_glimmer.MuseGlimmerRMSNorm
            and not self.qk_norm.with_scale
            and _has_no_hooks(self.qk_norm)
            and _valid_rope_pair(position_embeddings, hidden_states, self.head_dim)
        )
        want_attn_gate = _subsystems["attn_gate"]
        if not want_qk_rope and not want_attn_gate:
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_raw = self.q_proj(hidden_states)
        k_raw = self.k_proj(hidden_states)
        v_raw = self.v_proj(hidden_states)

        can_run_qk_rope = (
            want_qk_rope
            and _is_plain_cuda_tensor(q_raw)
            and _is_plain_cuda_tensor(k_raw)
            and _is_plain_cuda_tensor(v_raw)
            and q_raw.dtype == hidden_states.dtype
            and k_raw.dtype == hidden_states.dtype
            and v_raw.dtype == hidden_states.dtype
        )
        if can_run_qk_rope:
            cos, sin = position_embeddings if position_embeddings is not None else (None, None)
            q_out, k_out = muse_qk_norm_scale_rope(
                q_raw.view(hidden_shape),
                k_raw.view(hidden_shape),
                cos,
                sin,
                self.qk_norm.eps,
                float(self.qk_scale_factor),
            )
            query_states = q_out.transpose(1, 2)
            key_states = k_out.transpose(1, 2)
            value_states = v_raw.view(hidden_shape).transpose(1, 2)
        else:
            query_states = self.qk_norm(q_raw.view(hidden_shape).transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k_raw.view(hidden_shape).transpose(1, 2))
            value_states = v_raw.view(hidden_shape).transpose(1, 2)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = modeling_muse_glimmer.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin
                )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        gate = self.gate_proj(hidden_states)
        if (
            want_attn_gate
            and _is_plain_cuda_tensor(attn_output)
            and _is_plain_cuda_tensor(gate)
            and attn_output.dtype == gate.dtype
        ):
            attn_output = muse_sigmoid_mul(attn_output, gate)
        else:
            attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def _can_fuse_centered_norm(norm: nn.Module, ref: torch.Tensor) -> bool:
    return (
        type(norm) is modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        and _has_no_hooks(norm)
        and _is_plain_cuda_param(norm.weight, ref.device)
        and norm.weight.dtype == ref.dtype
    )


def _decoder_layer_forward(upstream: Callable) -> Callable:
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not (
            uses_muse_glimmer_kernels()
            and _subsystems["rms_norm"]
            and _subsystems["sandwich_norm"]
            and _is_plain_cuda_tensor(hidden_states)
            and hidden_states.shape[-1] <= MAX_FUSED_NORM_DIM
        ):
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        if (
            _is_plain_cuda_tensor(attn_out)
            and attn_out.dtype == residual.dtype
            and attn_out.shape == residual.shape
            and _can_fuse_centered_norm(self.post_attention_layernorm, residual)
            and _can_fuse_centered_norm(self.pre_feedforward_layernorm, residual)
        ):
            residual, hidden_states = muse_post_norm_add_pre_norm(
                residual,
                attn_out,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
                self.pre_feedforward_layernorm.eps,
            )
        else:
            residual = residual + self.post_attention_layernorm(attn_out)
            hidden_states = self.pre_feedforward_layernorm(residual)

        mlp_out = self.mlp(hidden_states)
        if (
            _is_plain_cuda_tensor(mlp_out)
            and mlp_out.dtype == residual.dtype
            and mlp_out.shape == residual.shape
            and _can_fuse_centered_norm(self.post_feedforward_layernorm, residual)
        ):
            return muse_post_norm_add(
                residual,
                mlp_out,
                self.post_feedforward_layernorm.weight,
                self.post_feedforward_layernorm.eps,
            )
        return residual + self.post_feedforward_layernorm(mlp_out)

    return forward


def _on_cuda_inputs(input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None) -> bool:
    probe = inputs_embeds if inputs_embeds is not None else input_ids
    return _is_plain_tensor(probe) and probe.is_cuda  # type: ignore[union-attr]


def _resolve_skip_logits(
    model: nn.Module,
    labels: torch.Tensor | None,
    kwargs: dict,
    explicit_skip: bool | None,
    *,
    on_cuda: bool,
    return_logits: bool,
) -> bool:
    has_labels = labels is not None or kwargs.get("shift_labels") is not None
    if explicit_skip and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if not uses_muse_glimmer_kernels() or not _subsystems["head"] or return_logits:
        return False
    if kwargs.get("use_token_scaling") or kwargs.get("label_smoothing") or kwargs.get("weight") is not None:
        return False
    if kwargs.get("return_dict", getattr(model.config, "return_dict", True)) is False:
        return False
    if explicit_skip is not None:
        return bool(explicit_skip)
    return bool(on_cuda and model.training and has_labels)


def _is_fusable_lm_head(model: nn.Module, hidden_states: torch.Tensor) -> bool:
    head = model.lm_head
    text_cfg = model.config.text_config
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    mult = getattr(text_cfg, "output_multiplier", None)
    return (
        model.loss_function is ForCausalLMLoss
        and type(head) is nn.Linear
        and type(head).forward is nn.Linear.forward
        and _has_no_hooks(head)
        and _is_plain_param(head.weight)
        and (head.bias is None or _is_plain_param(head.bias))
        and _is_plain_tensor(hidden_states)
        and hidden_states.dtype in SUPPORTED_MUSE_DTYPES
        and head.weight.dtype in SUPPORTED_MUSE_DTYPES
        and (head.bias is None or head.bias.dtype in SUPPORTED_MUSE_DTYPES)
        and isinstance(softcap, int | float)
        and softcap > 0.0
        and isinstance(mult, int | float)
    )


@torch.compiler.disable
def _supervised_muse_glimmer_loss(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervised-token (``shift_labels != ignore_index``) chunked softcap CE matching ``ForCausalLMLoss``."""
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    shift_labels = kwargs.get("shift_labels")
    if shift_labels is None:
        assert labels is not None
        padded = F.pad(labels, (0, 1), value=ignore_index)
        shift_labels = padded[..., 1:].contiguous()
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)
    if flat_hidden.shape[0] != flat_targets.shape[0]:
        raise ValueError(
            f"hidden_states rows ({flat_hidden.shape[0]}) must match shift_labels ({flat_targets.shape[0]})"
        )
    valid = flat_targets != ignore_index
    supervised_targets = flat_targets[valid]
    head = model.lm_head
    head_weight = head.weight
    head_bias = head.bias
    if supervised_targets.numel() == 0:
        zero = flat_hidden.float().sum() * 0.0
        if head_weight.requires_grad:
            zero = zero + head_weight.float().sum() * 0.0
        if head_bias is not None and head_bias.requires_grad:
            zero = zero + head_bias.float().sum() * 0.0
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(zero.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            loss = zero / denom
        else:
            loss = zero / 0.0
        return loss, flat_hidden.new_zeros((), dtype=torch.float32)

    supervised_hidden = flat_hidden[valid]
    text_cfg = model.config.text_config
    output_multiplier = float(text_cfg.output_multiplier)
    softcap = float(text_cfg.final_logit_softcapping)

    weight = head_weight if head_weight.requires_grad else head_weight.detach()
    bias = None if head_bias is None else (head_bias if head_bias.requires_grad else head_bias.detach())
    device_type = supervised_hidden.device.type
    if torch.is_autocast_enabled(device_type):
        gemm_dtype = torch.get_autocast_dtype(device_type)
        supervised_hidden = supervised_hidden.to(gemm_dtype)
        weight = weight.to(gemm_dtype)
        if bias is not None:
            bias = bias.to(gemm_dtype)
    else:
        supervised_hidden = supervised_hidden.to(weight.dtype)
        if bias is not None and bias.dtype != weight.dtype:
            bias = bias.to(weight.dtype)

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom_fp32 = num_items_in_batch.to(device=supervised_hidden.device, dtype=torch.float32).reshape(())
        else:
            denom_fp32 = torch.tensor(float(num_items_in_batch), device=supervised_hidden.device, dtype=torch.float32)
    else:
        denom_fp32 = torch.tensor(float(supervised_targets.numel()), device=supervised_hidden.device, dtype=torch.float32)

    if supervised_hidden.is_cuda:
        return muse_supervised_linear_softcap_ce(
            supervised_hidden.contiguous(),
            weight,
            bias,
            supervised_targets.contiguous(),
            denom_fp32,
            output_multiplier=output_multiplier,
            softcap=softcap,
            chunk_rows=DEFAULT_SOFTCAP_CE_CHUNK_ROWS,
        )

    chunk_rows = logit_chunk_rows(weight.shape[0])

    def chunk_ce(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h_chunk, weight, bias)
        logits = logits * output_multiplier
        logits = logits / softcap
        logits = torch.tanh(logits)
        logits = logits * softcap
        return cross_entropy_sum(logits, t_chunk)

    loss_sum = chunked_token_sum(chunk_ce, supervised_hidden, supervised_targets, chunk_rows)
    with torch.no_grad():
        correct = supervised_targets.new_zeros((), dtype=torch.long)
        for start in range(0, supervised_targets.numel(), chunk_rows):
            stop = start + chunk_rows
            raw = F.linear(supervised_hidden[start:stop], weight, bias)
            capped = torch.tanh((raw * output_multiplier) / softcap) * softcap
            preds = capped.argmax(dim=-1)
            correct = correct + (preds == supervised_targets[start:stop]).sum()

    loss = loss_sum / denom_fp32
    accuracy = correct.to(torch.float32) / supervised_targets.numel()
    return loss, accuracy


def _score_head_or_fallback(
    model: nn.Module, hidden_states: torch.Tensor, labels: torch.Tensor | None, kwargs: dict
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if _is_fusable_lm_head(model, hidden_states):
        loss, token_accuracy = _supervised_muse_glimmer_loss(model, hidden_states, labels, kwargs)
        return loss, None, token_accuracy
    text_cfg = model.config.text_config
    logits = model.lm_head(hidden_states)
    logits = logits * text_cfg.output_multiplier
    logits = logits / text_cfg.final_logit_softcapping
    logits = torch.tanh(logits)
    logits = logits * text_cfg.final_logit_softcapping
    loss = model.loss_function(logits, labels, text_cfg.vocab_size, **kwargs) if labels is not None else None
    return loss, logits, None


def _build_selective_gc_plan(
    backbone: nn.Module,
    probe: torch.Tensor,
    *,
    total_memory_bytes: int | None = None,
    allocated_bytes: int | None = None,
) -> frozenset[int] | None:
    """Select reverse-ordered checkpointed layers (global ``full_attention`` first) that fit within HBM headroom."""
    if not (
        uses_muse_glimmer_kernels()
        and _subsystems["selective_gc"]
        and backbone.training
        and torch.is_grad_enabled()
        and _is_plain_tensor(probe)
        and probe.dim() >= 2
    ):
        return None
    if total_memory_bytes is None:
        if not probe.is_cuda:
            return None
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            return None
    layers = getattr(backbone, "layers", None)
    if layers is None:
        return None
    has_active_dropout = any(isinstance(m, nn.Dropout) and m.training and m.p > 0.0 for m in layers.modules())
    layer_types = getattr(getattr(backbone, "config", None), "layer_types", None)
    active: list[tuple[int, bool]] = []
    for idx, layer in enumerate(layers):
        gc_fn = getattr(layer, "_gradient_checkpointing_func", None)
        if getattr(layer, "gradient_checkpointing", False) and gc_fn is not None:
            # Skip selective GC if any layer explicitly disabled checkpoint RNG preservation while dropout is active.
            inner_fn = getattr(gc_fn, "__wrapped__", gc_fn)
            if has_active_dropout and getattr(inner_fn, "keywords", {}).get("preserve_rng_state") is False:
                return None
            if isinstance(layer_types, list | tuple) and idx < len(layer_types):
                is_full = layer_types[idx] == "full_attention"
            else:
                is_full = getattr(getattr(layer, "self_attn", None), "sliding_window", 0) is None
            active.append((idx, is_full))
    if not active:
        return None
    total_tokens = int(probe.shape[0] * probe.shape[1])
    if total_tokens <= 0 or total_tokens > _SELECTIVE_GC_MAX_TOKENS:
        return None
    t_k = total_tokens / 1024.0
    tot_gib = (
        total_memory_bytes
        if total_memory_bytes is not None
        else torch.cuda.get_device_properties(probe.device).total_memory
    ) / (1024**3)
    alloc_gib = (
        allocated_bytes if allocated_bytes is not None else torch.cuda.memory_allocated(probe.device)
    ) / (1024**3)
    avail_gib = (
        tot_gib
        - _SELECTIVE_GC_SAFETY_GIB
        - alloc_gib
        - (_SELECTIVE_GC_BASE_FIXED_GIB + _SELECTIVE_GC_BASE_PER_1K_GIB * t_k)
    )
    layer_cost_1k = _SELECTIVE_GC_GIB_PER_LAYER_1K + (
        _SELECTIVE_GC_DROPOUT_EXTRA_GIB_PER_LAYER_1K if has_active_dropout else 0.0
    )
    per_layer_gib = layer_cost_1k * t_k
    skip_count = (
        max(0, min(len(active), int(avail_gib // per_layer_gib)))
        if (avail_gib > 0.0 and per_layer_gib > 0.0)
        else 0
    )
    if not skip_count:
        return None
    priority = [idx for idx, full in reversed(active) if full] + [idx for idx, full in reversed(active) if not full]
    return frozenset(priority[:skip_count])


def _conditional_generation_forward(upstream: Callable) -> Callable:
    """Supervised-token softcapped CE and VRAM-budget selective GC on training calls; stock ``upstream`` otherwise."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        kwargs.pop("return_token_accuracy", None)
        return_logits = bool(kwargs.pop("return_logits", False))
        on_cuda = _on_cuda_inputs(input_ids, inputs_embeds)
        if not _resolve_skip_logits(
            self, labels, kwargs, skip_logits, on_cuda=on_cuda, return_logits=return_logits
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        kwargs.pop("return_dict", None)
        backbone = getattr(self.model, "language_model", None)
        probe = inputs_embeds if inputs_embeds is not None else input_ids
        skip = (
            _build_selective_gc_plan(backbone, probe)
            if (
                backbone is not None
                and probe is not None
                and cache is None
                and pixel_values is None
                and pixel_values_videos is None
                and mm_encoder_outputs is None
            )
            else None
        )
        toggled = [backbone.layers[idx] for idx in sorted(skip)] if skip else []
        for layer in toggled:
            layer.gradient_checkpointing = False
        try:
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        finally:
            for layer in toggled:
                layer.gradient_checkpointing = True
        kept = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        loss, logits, token_accuracy = _score_head_or_fallback(self, kept, labels, kwargs)
        result = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        if token_accuracy is not None:
            result["token_accuracy"] = token_accuracy
        return result

    return forward


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Precompile every Muse Glimmer Triton kernel ``model``'s own geometry reaches on CUDA, forward and backward."""
    if not uses_muse_glimmer_kernels() or not torch.cuda.is_available():
        return
    backbones = [
        module for module in model.modules() if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextModel)
    ]
    if not backbones:
        return
    backbone = backbones[0]
    embed_weight = backbone.embed_tokens.weight
    if not _is_plain_cuda_param(embed_weight, embed_weight.device):
        return
    device, dtype = embed_weight.device, embed_weight.dtype
    cfg = backbone.config
    hidden = cfg.hidden_size
    head_dim = getattr(cfg, "head_dim", hidden // cfg.num_attention_heads)
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    inter = cfg.intermediate_size

    if hidden <= MAX_FUSED_NORM_DIM:
        train_centered = any(
            isinstance(m, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) and m.weight.requires_grad
            for m in backbone.modules()
        )
        x_probe = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        w_probe = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=train_centered)
        y_probe = muse_rms_norm(x_probe, w_probe, cfg.rms_norm_eps, offset=1.0)
        torch.autograd.grad(y_probe.sum(), (x_probe, w_probe) if train_centered else (x_probe,))

        post_eps = getattr(cfg, "post_norm_eps", cfg.rms_norm_eps)
        r_sw = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        x_sw = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        wp_sw = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=train_centered)
        wq_sw = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=train_centered)
        h_sw, y_sw = muse_post_norm_add_pre_norm(r_sw, x_sw, wp_sw, wq_sw, post_eps, cfg.rms_norm_eps)
        torch.autograd.grad(
            (h_sw.sum() + y_sw.sum()),
            (r_sw, x_sw, wp_sw, wq_sw) if train_centered else (r_sw, x_sw),
        )
        r_sw2 = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        x_sw2 = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        wp_sw2 = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=train_centered)
        o_sw2 = muse_post_norm_add(r_sw2, x_sw2, wp_sw2, post_eps)
        torch.autograd.grad(o_sw2.sum(), (r_sw2, x_sw2, wp_sw2) if train_centered else (r_sw2, x_sw2))

        train_final = getattr(backbone.norm, "weight", None) is not None and backbone.norm.weight.requires_grad
        x_probe2 = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        w_probe2 = torch.ones((hidden,), device=device, dtype=dtype, requires_grad=train_final)
        y_probe2 = muse_rms_norm(x_probe2, w_probe2, cfg.rms_norm_eps, offset=0.0)
        torch.autograd.grad(y_probe2.sum(), (x_probe2, w_probe2) if train_final else (x_probe2,))

        x_unw = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        y_unw = muse_rms_norm(x_unw, None, cfg.rms_norm_eps, offset=0.0)
        torch.autograd.grad(y_unw.sum(), (x_unw,))

    if head_dim in _SUPPORTED_HEAD_DIMS:
        for has_rope in (True, False):
            q_p = torch.zeros((1, 4, n_q, head_dim), device=device, dtype=dtype, requires_grad=True)
            k_p = torch.zeros((1, 4, n_kv, head_dim), device=device, dtype=dtype, requires_grad=True)
            cos_p = torch.ones((1, 4, head_dim), device=device, dtype=dtype) if has_rope else None
            sin_p = torch.zeros((1, 4, head_dim), device=device, dtype=dtype) if has_rope else None
            qo, ko = muse_qk_norm_scale_rope(q_p, k_p, cos_p, sin_p, cfg.rms_norm_eps, float(cfg.qk_scale_factor))
            torch.autograd.grad((qo.sum() + ko.sum()), (q_p, k_p))

    attn_width = n_q * head_dim
    a_p = torch.zeros((4, attn_width), device=device, dtype=dtype, requires_grad=True)
    g_p = torch.zeros((4, attn_width), device=device, dtype=dtype, requires_grad=True)
    sm_out = muse_sigmoid_mul(a_p, g_p)
    torch.autograd.grad(sm_out.sum(), (a_p, g_p))

    if fused_glu_enabled():
        gate_p = torch.zeros((4, inter), device=device, dtype=dtype, requires_grad=True)
        up_p = torch.zeros((4, inter), device=device, dtype=dtype, requires_grad=True)
        glu_out = GluCombine.silu()(gate_p, up_p)
        torch.autograd.grad(glu_out.sum(), (gate_p, up_p))
        gu_p = torch.zeros((4, 2 * inter), device=device, dtype=dtype, requires_grad=True)
        glu_packed_out = GluCombine.silu().packed(gu_p)
        torch.autograd.grad(glu_packed_out.sum(), (gu_p,))

    head = getattr(model, "lm_head", None)
    if (
        isinstance(head, nn.Linear)
        and _is_plain_cuda_param(head.weight, device)
        and head.weight.dtype == dtype
        and getattr(cfg, "final_logit_softcapping", None) is not None
        and getattr(cfg, "output_multiplier", None) is not None
    ):
        h_p = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
        t_p = torch.zeros((4,), device=device, dtype=torch.long)
        denom_p = torch.tensor(4.0, device=device, dtype=torch.float32)
        if head.weight.requires_grad:
            w_p = torch.zeros((min(head.weight.shape[0], 4096), hidden), device=device, dtype=dtype, requires_grad=True)
            loss_p, _ = muse_supervised_linear_softcap_ce(
                h_p,
                w_p,
                None,
                t_p,
                denom_p,
                output_multiplier=float(cfg.output_multiplier),
                softcap=float(cfg.final_logit_softcapping),
            )
            torch.autograd.grad(loss_p, (h_p, w_p))
        else:
            loss_p, _ = muse_supervised_linear_softcap_ce(
                h_p,
                head.weight.detach(),
                head.bias.detach() if head.bias is not None else None,
                t_p,
                denom_p,
                output_multiplier=float(cfg.output_multiplier),
                softcap=float(cfg.final_logit_softcapping),
            )
            torch.autograd.grad(loss_p, (h_p,))


_PATCHED_CENTERED_RMS_NORM_FORWARD = _centered_rms_norm_forward(UPSTREAM_CENTERED_RMS_NORM_FORWARD)
_PATCHED_RMS_NORM_FORWARD = _rms_norm_forward(UPSTREAM_RMS_NORM_FORWARD)
_PATCHED_MLP_FORWARD = _mlp_forward(UPSTREAM_TEXT_MLP_FORWARD)
_PATCHED_ATTENTION_FORWARD = _attention_forward(UPSTREAM_TEXT_ATTENTION_FORWARD)
_PATCHED_DECODER_LAYER_FORWARD = _decoder_layer_forward(UPSTREAM_DECODER_LAYER_FORWARD)
_PATCHED_CONDITIONAL_GEN_FORWARD = _conditional_generation_forward(UPSTREAM_CONDITIONAL_GENERATION_FORWARD)


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer's fused forwards and load-time kernel warm-up. Idempotent."""
    apply_peft_lora_patches()
    register_kernel_warmup(warm_muse_glimmer_kernels)
    centered_cls = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered_cls.forward is _PATCHED_CENTERED_RMS_NORM_FORWARD:
        return
    rms_cls = modeling_muse_glimmer.MuseGlimmerRMSNorm
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    attn_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    decoder_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    cg_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration

    verify_upstream_parameters(centered_cls.forward, ("self", "x"), "_centered_rms_norm_forward")
    verify_upstream_parameters(rms_cls.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(attn_cls.forward, _ATTENTION_PARAMETERS, "_attention_forward")
    verify_upstream_parameters(decoder_cls.forward, _DECODER_LAYER_PARAMETERS, "_decoder_layer_forward")
    verify_upstream_parameters(cg_cls.forward, _CONDITIONAL_GENERATION_PARAMETERS, "_conditional_generation_forward")

    patch_layer_forward(centered_cls, _PATCHED_CENTERED_RMS_NORM_FORWARD)
    patch_layer_forward(rms_cls, _PATCHED_RMS_NORM_FORWARD)
    patch_layer_forward(mlp_cls, _PATCHED_MLP_FORWARD)
    patch_layer_forward(attn_cls, _PATCHED_ATTENTION_FORWARD)
    patch_layer_forward(decoder_cls, _PATCHED_DECODER_LAYER_FORWARD)
    patch_layer_forward(cg_cls, _PATCHED_CONDITIONAL_GEN_FORWARD)
