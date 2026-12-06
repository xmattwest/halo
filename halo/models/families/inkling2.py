"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, fused attention residuals, message gates and softcapped SwiGLU, and the
supervised-token softcapped cross-entropy head."""

from __future__ import annotations

import contextlib
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.inkling2_conv import (
    dynamic_short_conv1d,
    short_conv1d,
    warm_dynamic_short_conv_kernels,
    warm_short_conv_kernels,
)
from halo.kernels.inkling2_ops import (
    can_fuse_head_dim,
    can_fuse_topk_router_post,
    inkling2_l2_clip,
    inkling2_log_scale,
    inkling2_sigmoid_gate,
    inkling2_topk_router_post,
    inkling2_unweighted_rms_norm,
    warm_inkling2_r3_kernels,
)
from halo.kernels.inkling2_residual import (
    attention_residual,
    dual_rms_norm_cat,
    packed_tanh_gate_combine,
    tanh_gate_combine,
    warm_attention_residual_kernel,
    warm_message_gate_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_DOC_POS_I32_ATTR = "_inkling2_doc_pos_i32"
_CONV_MASK_U8_ATTR = "_inkling2_conv_mask_u8"
_PACKED_GATE_CACHE_ATTR = "_inkling2_packed_gate_proj_cache"

_UNWEIGHTED_NORM_FORWARDS = (
    inkling2_modeling.Inkling2UnweightedRMSNorm.forward,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm.forward,
)
_IS_INKLING2_UNWEIGHTED_NORM_ATTR = "_is_inkling2_unweighted_norm"
_IS_INKLING2_L2_CLIP_ATTR = "_is_inkling2_l2_clip"
_IS_INKLING2_SCALED_L2_CLIP_ATTR = "_is_inkling2_scaled_l2_clip"
_IS_INKLING2_LOG_SCALED_L2_CLIP_ATTR = "_is_inkling2_log_scaled_l2_clip"
_KV_PROJ_PARAMETERS = ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs")
_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)
_CONDITIONAL_GENERATION_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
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

_r3_subsystems = {
    "o_gate": True,
    "qk_rel_clip": True,
    "v_norm": True,
    "router_post": True,
    "qkv_transpose": True,
}


def uses_inkling2_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_INKLING2_KERNELS", True)


def r3_subsystem_enabled(name: str) -> bool:
    """Whether R3 kernel subsystem ``name`` is active alongside ``HALO_INKLING2_KERNELS``."""
    return uses_inkling2_kernels() and _r3_subsystems[name]


@contextlib.contextmanager
def inkling2_r3_subsystems(**overrides: bool):
    """Temporarily toggle individual R3 Inkling-2 kernel subsystems for bisection and parity checks."""
    unknown = set(overrides) - set(_r3_subsystems)
    if unknown:
        raise KeyError(f"Unknown Inkling-2 R3 subsystem(s): {sorted(unknown)}")
    previous = {key: _r3_subsystems[key] for key in overrides}
    _r3_subsystems.update(overrides)
    try:
        yield
    finally:
        _r3_subsystems.update(previous)


def _has_no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_unweighted_norm(norm: nn.Module) -> bool:
    fwd = type(norm).forward
    return _has_no_hooks(norm) and (
        fwd in _UNWEIGHTED_NORM_FORWARDS or getattr(fwd, _IS_INKLING2_UNWEIGHTED_NORM_ATTR, False)
    )


def _is_plain_cuda_param(param: torch.Tensor) -> bool:
    return (
        type(param) is nn.Parameter
        and param.is_cuda
        and param.dtype in _SUPPORTED_DTYPES
        and (not param.numel() or bool(param.data_ptr()))
    )


def _valid_pos_ids_4d(states: torch.Tensor, position_ids: torch.Tensor | None) -> bool:
    return (
        position_ids is not None
        and states.dim() == 4
        and position_ids.is_cuda
        and position_ids.device == states.device
        and position_ids.dim() == 2
        and position_ids.dtype in (torch.int32, torch.int64)
        and position_ids.shape[1] == states.shape[1]
        and position_ids.shape[0] in (1, states.shape[0])
    )


def _is_sigmoid_score_fn(score_fn) -> bool:
    return score_fn is torch.sigmoid or isinstance(score_fn, nn.Sigmoid)


def _can_fuse_attention_residual(
    module: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
) -> bool:
    return (
        uses_inkling2_kernels()
        and partial_block_states.is_cuda
        and block_states.is_cuda
        and (query.is_cuda or partial_block_states.device == query.device)
        and partial_block_states.dtype in _SUPPORTED_DTYPES
        and block_states.dtype in _SUPPORTED_DTYPES
        and query.dtype in _SUPPORTED_DTYPES
        and type(module.query) is nn.Parameter
        and (not query.numel() or bool(query.data_ptr()))
        and _is_plain_unweighted_norm(module.norm)
    )


def _can_fuse_message_gate(module: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor) -> bool:
    return (
        uses_inkling2_kernels()
        and hidden_states.is_cuda
        and message.is_cuda
        and (module.down_proj.weight.is_cuda or hidden_states.device == module.down_proj.weight.device)
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and message.dtype in _SUPPORTED_DTYPES
        and module.down_proj.weight.dtype in _SUPPORTED_DTYPES
        and _is_plain_unweighted_norm(module.norm)
    )


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    bias = self.e_score_correction_bias
    if (
        r3_subsystem_enabled("router_post")
        and _is_sigmoid_score_fn(self.score_fn)
        and type(bias) is torch.Tensor
        and can_fuse_topk_router_post(logits, bias, self.top_k)
    ):
        weights, indices = inkling2_topk_router_post(
            logits, bias, self.top_k, self.routed_scaling_factor, _TOPK_WEIGHT_NORM_EPS
        )
        return logits, weights, indices
    scores = self.score_fn(logits)
    indices = torch.topk(scores + bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: on the Triton kernel where supported, else two matmuls and
    a softmax over the blocks in fp32."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    if _can_fuse_attention_residual(self, block_states, partial_block_states, queries):
        return attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _can_pack_gate_projs(module: nn.Module) -> bool:
    fg, mg = module.forget_gate_proj, module.message_gate_proj
    return (
        type(fg) is nn.Linear
        and type(mg) is nn.Linear
        and type(fg).forward is nn.Linear.forward
        and type(mg).forward is nn.Linear.forward
        and fg.bias is None
        and mg.bias is None
        and _has_no_hooks(fg)
        and _has_no_hooks(mg)
        and type(fg.weight) is nn.Parameter
        and type(mg.weight) is nn.Parameter
        and fg.weight.dtype == mg.weight.dtype
        and fg.weight.dtype in _SUPPORTED_DTYPES
        and (not fg.weight.numel() or bool(fg.weight.data_ptr()))
        and (not mg.weight.numel() or bool(mg.weight.data_ptr()))
    )


def _packed_gate_weight(module: nn.Module) -> torch.Tensor:
    fg_w, mg_w = module.forget_gate_proj.weight, module.message_gate_proj.weight
    if fg_w.requires_grad or mg_w.requires_grad:
        return torch.cat([fg_w, mg_w], dim=0)
    key = (fg_w._version, mg_w._version, fg_w.data_ptr(), mg_w.data_ptr(), fg_w.dtype)
    cached = getattr(module, _PACKED_GATE_CACHE_ATTR, None)
    if cached is None or cached[0] != key:
        packed = torch.cat([fg_w.detach(), mg_w.detach()], dim=0).contiguous()
        setattr(module, _PACKED_GATE_CACHE_ATTR, (key, packed))
        return packed
    return cached[1]


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if _can_fuse_message_gate(self, hidden_states, message):
        gate_in = dual_rms_norm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        if _can_pack_gate_projs(self):
            packed_w = _packed_gate_weight(self)
            gate_hidden = self.down_proj(gate_in).to(packed_w.dtype)
            both_raw = F.linear(gate_hidden, packed_w)
            return packed_tanh_gate_combine(both_raw, hidden_states, message)
        gate_hidden_states = self.down_proj(gate_in).float()
        forget_raw = _gate_projection(self.forget_gate_proj, gate_hidden_states)
        message_raw = _gate_projection(self.message_gate_proj, gate_hidden_states)
        return tanh_gate_combine(forget_raw, message_raw, hidden_states, message)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`."""
    queries = self.query[loop_layer_idx]
    if _can_fuse_attention_residual(self, block_states, partial_block_states, queries):
        return attention_residual(block_states, partial_block_states, queries, self.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _softcapped_swiglu_forward(upstream):
    """Unwrapped ``Inkling2[Loop]SoftcappedSwiGLU`` on the fused kernel; EP layers latch the same combine directly."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and gate.dtype in _SUPPORTED_DTYPES and up.dtype == gate.dtype and fused_glu_enabled():
            return GluCombine.softcapped_silu(self.gate_softcap.softcap, self.up_softcap.softcap)(gate, up)
        return upstream(self, gate, up)

    return forward


def _slice_logits_to_keep(hidden_states: torch.Tensor, logits_to_keep: int | torch.Tensor) -> torch.Tensor:
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    return hidden_states[:, slice_indices, :]


def _is_fusable_lm_head(model: nn.Module, hidden_states: torch.Tensor) -> bool:
    head = model.lm_head
    softcap_mod = getattr(model, "logit_softcap", None)
    softcap = getattr(softcap_mod, "softcap", None)
    return (
        model.loss_function is ForCausalLMLoss
        and type(head) is nn.Linear
        and type(head).forward is nn.Linear.forward
        and head.bias is None
        and _has_no_hooks(head)
        and softcap_mod is not None
        and _has_no_hooks(softcap_mod)
        and isinstance(softcap, int | float)
        and softcap > 0.0
        and type(head.weight) is nn.Parameter
        and (not head.weight.numel() or bool(head.weight.data_ptr()))
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and head.weight.dtype in _SUPPORTED_DTYPES
    )


def _on_cuda_inputs(input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None) -> bool:
    probe = inputs_embeds if inputs_embeds is not None else input_ids
    return probe is not None and probe.is_cuda


def _resolve_skip_logits(
    model: nn.Module, labels: torch.Tensor | None, kwargs: dict, explicit_skip: bool | None, *, on_cuda: bool
) -> bool:
    has_labels = labels is not None or kwargs.get("shift_labels") is not None
    if explicit_skip and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if not uses_inkling2_kernels():
        return False
    if kwargs.get("use_token_scaling") or kwargs.get("label_smoothing") or kwargs.get("weight") is not None:
        return False
    if kwargs.get("return_dict", getattr(model.config, "return_dict", True)) is False:
        return False
    if explicit_skip is not None:
        return bool(explicit_skip)
    return bool(on_cuda and model.training and has_labels)


@torch.compiler.disable
def _supervised_softcap_loss(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Softcapped cross-entropy over ``shift_labels != ignore_index`` only, matching ``ForCausalLMLoss`` without
    materializing the ``[B, S, V]`` fp32 logits or projecting masked prompt positions."""
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    num_items_in_batch = kwargs.get("num_items_in_batch")
    shift_labels = kwargs.get("shift_labels")
    if shift_labels is None:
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
    head_weight = model.lm_head.weight
    if supervised_targets.numel() == 0:
        zero = flat_hidden.float().sum() * 0.0
        if head_weight.requires_grad:
            zero = zero + head_weight.float().sum() * 0.0
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(zero.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            loss = zero / denom
        else:
            loss = zero / 0.0
        return loss, flat_hidden.new_zeros((), dtype=torch.float32)

    supervised_hidden = flat_hidden[valid]
    softcap = float(model.logit_softcap.softcap)
    weight = head_weight if head_weight.requires_grad else head_weight.detach()
    device_type = supervised_hidden.device.type
    if torch.is_autocast_enabled(device_type):
        gemm_dtype = torch.get_autocast_dtype(device_type)
        supervised_hidden = supervised_hidden.to(gemm_dtype)
        weight = weight.to(gemm_dtype)
    else:
        supervised_hidden = supervised_hidden.to(weight.dtype)

    if supervised_hidden.is_cuda:
        result = liger_fused_linear_cross_entropy(
            supervised_hidden.contiguous(),
            weight,
            supervised_targets.contiguous(),
            None,
            ignore_index=ignore_index,
            reduction="sum",
            softcap=softcap,
            accum_dtype=torch.float32,
            return_predicted_tokens=True,
        )
        loss_sum, predicted = result.loss, result.predicted_tokens
        correct = (predicted == supervised_targets).sum()
    else:
        chunk_rows = logit_chunk_rows(weight.shape[0])

        def chunk_ce(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
            logits = torch.tanh(F.linear(h_chunk, weight).float() / softcap) * softcap
            return cross_entropy_sum(logits, t_chunk)

        loss_sum = chunked_token_sum(chunk_ce, supervised_hidden, supervised_targets, chunk_rows)
        with torch.no_grad():
            correct = supervised_targets.new_zeros((), dtype=torch.long)
            for start in range(0, supervised_targets.numel(), chunk_rows):
                stop = start + chunk_rows
                preds = F.linear(supervised_hidden[start:stop], weight).argmax(dim=-1)
                correct = correct + (preds == supervised_targets[start:stop]).sum()

    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = loss_sum / denom
    else:
        loss = loss_sum / supervised_targets.numel()
    accuracy = correct.to(torch.float32) / supervised_targets.numel()
    return loss, accuracy


def _score_head_or_fallback(
    model: nn.Module, hidden_states: torch.Tensor, labels: torch.Tensor | None, kwargs: dict
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if _is_fusable_lm_head(model, hidden_states):
        loss, token_accuracy = _supervised_softcap_loss(model, hidden_states, labels, kwargs)
        return loss, None, token_accuracy
    logits = model.logit_softcap(model.lm_head(hidden_states).float())
    loss = model.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
    return loss, logits, None


def _causal_lm_forward(upstream, output_cls):
    """Training forwards with labels score supervised tokens through the fused softcap CE; every other call runs
    ``upstream``."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        kwargs.pop("return_token_accuracy", None)
        on_cuda = _on_cuda_inputs(input_ids, inputs_embeds)
        if not _resolve_skip_logits(self, labels, kwargs, skip_logits, on_cuda=on_cuda):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        kwargs.pop("return_dict", None)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        kept = _slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        loss, logits, token_accuracy = _score_head_or_fallback(self, kept, labels, kwargs)
        result = output_cls(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
        if token_accuracy is not None:
            result["token_accuracy"] = token_accuracy
        return result

    return forward


def _conditional_generation_forward(upstream, output_cls):
    """Composite counterpart of :func:`_causal_lm_forward`, preserving image and video outputs."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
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
        on_cuda = _on_cuda_inputs(input_ids, inputs_embeds)
        if not _resolve_skip_logits(self, labels, kwargs, skip_logits, on_cuda=on_cuda):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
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
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        kept = _slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        loss, logits, token_accuracy = _score_head_or_fallback(self, kept, labels, kwargs)
        result = output_cls(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        if token_accuracy is not None:
            result["token_accuracy"] = token_accuracy
        return result

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _conv_mask_u8(conv_mask: torch.Tensor | None) -> torch.Tensor | None:
    if conv_mask is None:
        return None
    cached = getattr(conv_mask, _CONV_MASK_U8_ATTR, None)
    if cached is None:
        cached = (conv_mask != 0).to(torch.uint8).contiguous()
        setattr(conv_mask, _CONV_MASK_U8_ATTR, cached)
    return cached


def _conv_doc_positions_i32(convolution: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor | None:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2 or convolution.conv_kernel_size <= 1:
        return None
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return None
    if hidden_states.shape[0] != 1:
        if crossing_taps(positions, convolution.conv_kernel_size):
            raise ValueError(
                f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
                "run as one [1, N] row."
            )
        return None
    doc_i32 = getattr(positions, _DOC_POS_I32_ATTR, None)
    if doc_i32 is None:
        doc_i32 = positions[0].to(torch.int32).contiguous()
        setattr(positions, _DOC_POS_I32_ATTR, doc_i32)
    return doc_i32


def _can_fuse_short_conv(
    module: nn.Module, hidden_states: torch.Tensor, cache, kwargs: dict, *, is_dynamic: bool
) -> bool:
    if not (
        uses_inkling2_kernels()
        and hidden_states.is_cuda
        and cache is None
        and kwargs.get("seq_idx") is None
        and hidden_states.dtype in _SUPPORTED_DTYPES
        and _has_no_hooks(module)
    ):
        return False
    if is_dynamic:
        sw = module.static_weight
        return (
            sw.is_cuda
            and sw.dtype in _SUPPORTED_DTYPES
            and type(sw) is nn.Parameter
            and (not sw.numel() or bool(sw.data_ptr()))
        )
    conv = module.conv1d
    return (
        _has_no_hooks(conv)
        and conv.weight.is_cuda
        and conv.weight.dtype in _SUPPORTED_DTYPES
        and type(conv.weight) is nn.Parameter
        and (not conv.weight.numel() or bool(conv.weight.data_ptr()))
        and (conv.bias is None or (type(conv.bias) is nn.Parameter and conv.bias.dtype in _SUPPORTED_DTYPES))
    )


def _short_convolution_forward(upstream):
    """On CUDA without a cache, runs the channel-last Triton short convolution directly on ``[B, S, D]``; otherwise
    runs the upstream convolution less any taps reaching into a packed row's previous document."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _can_fuse_short_conv(self, hidden_states, cache, kwargs, is_dynamic=False):
            doc_pos_i32 = _conv_doc_positions_i32(self, hidden_states)
            mask_u8 = _conv_mask_u8(conv_mask)
            return short_conv1d(hidden_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, mask_u8, doc_pos_i32)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a cache, runs the channel-last Triton dynamic short convolution directly on ``[B, S, D]``;
    otherwise runs the upstream convolution with packed-document crossing taps zeroed."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if _can_fuse_short_conv(self, hidden_states, cache, kwargs, is_dynamic=True):
            doc_pos_i32 = _conv_doc_positions_i32(self, hidden_states)
            mask_u8 = _conv_mask_u8(conv_mask)
            batch_size, seq_len, _ = hidden_states.shape
            dyn_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            return dynamic_short_conv1d(
                hidden_states, self.static_weight, dyn_weights, mask_u8, doc_pos_i32, self.num_heads
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def warm_inkling2_residuals(model: nn.Module) -> None:
    """Precompile every attention-residual, message-gate and fused-head kernel ``model``'s own geometry reaches on
    CUDA, forward and backward. Rank-local, no collective; a no-op with ``HALO_INKLING2_KERNELS=0``."""
    if not uses_inkling2_kernels() or not torch.cuda.is_available():
        return
    text_backbones = [
        module
        for module in model.modules()
        if isinstance(module, inkling2_modeling.Inkling2TextModel | inkling2_loop_modeling.Inkling2LoopTextModel)
    ]
    if not text_backbones:
        return
    backbone = text_backbones[0]
    embed_weight = backbone.embed_tokens.weight
    device, embed_dtype = embed_weight.device, embed_weight.dtype
    if device.type != "cuda" or embed_dtype not in _SUPPORTED_DTYPES:
        return
    hidden = embed_weight.shape[-1]
    residual_shapes: set[tuple] = set()
    gate_shapes: set[tuple] = set()

    def add_residual(module, partial_dtype: torch.dtype, blocks: int, queries: int) -> None:
        q_dtypes = {embed_dtype, module.query.dtype} & set(_SUPPORTED_DTYPES)
        train_modes = (False, True) if module.query.requires_grad else (False,)
        for q_dt in q_dtypes:
            for train_q in train_modes:
                residual_shapes.add((embed_dtype, partial_dtype, q_dt, blocks, queries, module.norm.eps, train_q))

    b_fin = 0
    for layer in backbone.layers:
        attn_in = getattr(layer, "attention_input", None)
        if attn_in is not None:
            add_residual(attn_in, embed_dtype, b_fin, attn_in.query.numel() // hidden)
        if layer.is_block_boundary:
            b_fin += 1
        mlp_in = layer.mlp_input
        add_residual(mlp_in, torch.float32, b_fin, mlp_in.query.numel() // hidden)

    final_in = backbone.final_input
    add_residual(final_in, embed_dtype, b_fin, final_in.query.numel() // hidden)

    if isinstance(backbone, inkling2_loop_modeling.Inkling2LoopTextModel) and backbone.config.loop_num_passes > 1:
        loop_start = backbone.config.loop_layer_index_start
        loop_end = backbone.config.loop_layer_index_end
        loop_blocks = sum(1 for layer in backbone.layers[loop_start:loop_end] if layer.is_block_boundary)
        add_residual(backbone.message_input, embed_dtype, max(0, loop_blocks - 1), 4)
        for layer in backbone.layers[loop_start:loop_end]:
            for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                gate = getattr(layer, attr, None)
                if gate is not None:
                    for proj_dt in {embed_dtype, gate.down_proj.weight.dtype} & set(_SUPPORTED_DTYPES):
                        gate_shapes.add((torch.float32, torch.float32, proj_dt, torch.float32, gate.norm.eps))

    for b_dt, p_dt, q_dt, bf, qc, eps, train_q in sorted(residual_shapes, key=str):
        warm_attention_residual_kernel(device, b_dt, p_dt, q_dt, bf, qc, hidden, eps, train_query=train_q)
    for h_dt, m_dt, proj_dt, raw_dt, eps in sorted(gate_shapes, key=str):
        warm_message_gate_kernels(device, h_dt, m_dt, proj_dt, raw_dt, hidden, eps)

    short_conv_shapes: set[tuple] = set()
    dyn_conv_shapes: set[tuple] = set()
    short_conv_cls = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
    dyn_conv_cls = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    for module in backbone.modules():
        if isinstance(module, short_conv_cls):
            w = module.conv1d.weight
            if w.dtype in _SUPPORTED_DTYPES:
                has_b = module.conv1d.bias is not None
                train_w = bool(w.requires_grad or (has_b and module.conv1d.bias.requires_grad))
                short_conv_shapes.add((embed_dtype, w.dtype, w.shape[0], w.shape[-1], has_b, train_w))
        elif isinstance(module, dyn_conv_cls):
            sw = module.static_weight
            dyn_dt = module.weight_proj.weight.dtype
            if sw.dtype in _SUPPORTED_DTYPES and dyn_dt in _SUPPORTED_DTYPES:
                hdim = sw.shape[-1] // module.num_heads
                dyn_conv_shapes.add((embed_dtype, sw.dtype, dyn_dt, module.num_heads, hdim, sw.shape[0], bool(sw.requires_grad)))

    for x_dt, w_dt, ch, ks, has_b, train_w in sorted(short_conv_shapes, key=str):
        warm_short_conv_kernels(device, x_dt, w_dt, ch, ks, has_bias=has_b, train_weight=train_w)
    for x_dt, sw_dt, dyn_dt, nh, hd, ks, train_sw in sorted(dyn_conv_shapes, key=str):
        warm_dynamic_short_conv_kernels(device, x_dt, sw_dt, dyn_dt, nh, hd, ks, train_static=train_sw)

    gate_dims: set[int] = set()
    clip_specs: set[tuple[int, int, bool, bool, bool, bool]] = set()
    rms_specs: set[tuple[int, int, bool]] = set()
    router_specs: set[tuple[int, int]] = set()
    gated_out_cls = (
        inkling2_modeling.Inkling2GatedOutputProjection,
        inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
    )
    q_proj_cls = (inkling2_modeling.Inkling2QueryProjection, inkling2_loop_modeling.Inkling2LoopQueryProjection)
    kv_proj_cls = (
        inkling2_modeling.Inkling2KeyValueProjection,
        inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
    )
    rel_bias_cls = (
        inkling2_modeling.Inkling2RelativePositionBias,
        inkling2_loop_modeling.Inkling2LoopRelativePositionBias,
    )
    log_scaled_cls = (
        inkling2_modeling.Inkling2LogScaledL2Clip,
        inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
    )
    l2_clip_cls = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
    for module in backbone.modules():
        if isinstance(module, gated_out_cls):
            gate_dims.add(module.linear.in_features)
        elif isinstance(module, q_proj_cls):
            has_log = isinstance(module.norm, log_scaled_cls)
            nh, hd = module.norm.scale.shape
            clip_specs.add((nh, hd, True, has_log, True, bool(module.norm.scale.requires_grad)))
        elif isinstance(module, kv_proj_cls):
            nh = module.linear.out_features // module.head_dim
            if isinstance(module.norm, l2_clip_cls):
                clip_specs.add((nh, module.head_dim, False, False, True, False))
            else:
                rms_specs.add((nh, module.head_dim, True))
        elif isinstance(module, rel_bias_cls):
            has_log = isinstance(module.norm, log_scaled_cls)
            nh, hd = module.norm.scale.shape
            clip_specs.add((nh, hd, True, has_log, False, bool(module.norm.scale.requires_grad)))
        elif hasattr(module, "num_experts") and hasattr(module, "top_k"):
            ne, tk = module.num_experts, module.top_k
            if isinstance(ne, int) and isinstance(tk, int):
                router_specs.add((ne, tk))
    warm_inkling2_r3_kernels(
        device,
        embed_dtype,
        gate_dims=tuple(sorted(gate_dims)),
        clip_specs=tuple(sorted(clip_specs)),
        rms_specs=tuple(sorted(rms_specs)),
        router_specs=tuple(sorted(router_specs)),
    )

    lm_head = getattr(model, "lm_head", None)
    softcap_mod = getattr(model, "logit_softcap", None)
    if (
        isinstance(lm_head, nn.Linear)
        and lm_head.weight.device.type == "cuda"
        and lm_head.weight.dtype in _SUPPORTED_DTYPES
        and softcap_mod is not None
    ):
        probe_h = torch.zeros((2, hidden), device=device, dtype=lm_head.weight.dtype, requires_grad=True)
        probe_t = torch.zeros((2,), device=device, dtype=torch.long)
        probe_w = lm_head.weight if lm_head.weight.requires_grad else lm_head.weight.detach()
        res = liger_fused_linear_cross_entropy(
            probe_h,
            probe_w,
            probe_t,
            None,
            ignore_index=LABEL_IGNORE_INDEX,
            reduction="sum",
            softcap=float(softcap_mod.softcap),
            accum_dtype=torch.float32,
            return_predicted_tokens=True,
        )
        torch.autograd.grad(res.loss, (probe_h, probe_w) if probe_w.requires_grad else (probe_h,))


def _unweighted_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            r3_subsystem_enabled("v_norm")
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and hidden_states.dim() >= 1
            and can_fuse_head_dim(hidden_states.shape[-1])
        ):
            return inkling2_unweighted_rms_norm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    setattr(forward, _IS_INKLING2_UNWEIGHTED_NORM_ATTR, True)
    return forward


def _l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            r3_subsystem_enabled("qk_rel_clip")
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and hidden_states.dim() >= 1
            and can_fuse_head_dim(hidden_states.shape[-1])
        ):
            return inkling2_l2_clip(hidden_states, None, self.threshold)
        return upstream(self, hidden_states)

    setattr(forward, _IS_INKLING2_L2_CLIP_ATTR, True)
    return forward


def _scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            r3_subsystem_enabled("qk_rel_clip")
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and hidden_states.dim() >= 2
            and _is_plain_cuda_param(self.scale)
            and self.scale.device == hidden_states.device
            and hidden_states.shape[-2:] == self.scale.shape
            and can_fuse_head_dim(hidden_states.shape[-1])
        ):
            return inkling2_l2_clip(hidden_states, self.scale, self.threshold)
        return upstream(self, hidden_states, position_ids)

    setattr(forward, _IS_INKLING2_SCALED_L2_CLIP_ATTR, True)
    return forward


def _log_scale_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            r3_subsystem_enabled("qk_rel_clip")
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and _valid_pos_ids_4d(hidden_states, position_ids)
            and self.log_scaling_n_floor > 0
        ):
            return inkling2_log_scale(hidden_states, position_ids, self.log_scaling_alpha, self.log_scaling_n_floor)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            r3_subsystem_enabled("qk_rel_clip")
            and hidden_states.is_cuda
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and _valid_pos_ids_4d(hidden_states, position_ids)
            and _is_plain_cuda_param(self.scale)
            and self.scale.device == hidden_states.device
            and hidden_states.shape[-2:] == self.scale.shape
            and can_fuse_head_dim(hidden_states.shape[-1])
            and _has_no_hooks(self.l2_clip)
            and _has_no_hooks(self.log_scale)
            and self.log_scale.log_scaling_n_floor > 0
        ):
            return inkling2_l2_clip(
                hidden_states,
                self.scale,
                self.l2_clip.threshold,
                position_ids,
                self.log_scale.log_scaling_alpha,
                self.log_scale.log_scaling_n_floor,
            )
        return upstream(self, hidden_states, position_ids)

    setattr(forward, _IS_INKLING2_LOG_SCALED_L2_CLIP_ATTR, True)
    return forward


def _query_projection_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if not (r3_subsystem_enabled("qkv_transpose") and r3_subsystem_enabled("qk_rel_clip")):
            return upstream(self, hidden_states, position_ids)
        norm = self.norm
        if not _has_no_hooks(norm):
            return upstream(self, hidden_states, position_ids)
        states = self.linear(hidden_states)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        if (
            states.is_cuda
            and states.dtype in _SUPPORTED_DTYPES
            and states.dim() == 4
            and can_fuse_head_dim(self.head_dim)
        ):
            norm_fwd = type(norm).forward
            if (
                getattr(norm_fwd, _IS_INKLING2_SCALED_L2_CLIP_ATTR, False)
                and _is_plain_cuda_param(norm.scale)
                and norm.scale.device == states.device
                and states.shape[-2:] == norm.scale.shape
            ):
                return inkling2_l2_clip(states, norm.scale, norm.threshold, transpose_bh=True)
            if (
                getattr(norm_fwd, _IS_INKLING2_LOG_SCALED_L2_CLIP_ATTR, False)
                and _valid_pos_ids_4d(states, position_ids)
                and _is_plain_cuda_param(norm.scale)
                and norm.scale.device == states.device
                and states.shape[-2:] == norm.scale.shape
                and _has_no_hooks(norm.l2_clip)
                and _has_no_hooks(norm.log_scale)
                and norm.log_scale.log_scaling_n_floor > 0
            ):
                return inkling2_l2_clip(
                    states,
                    norm.scale,
                    norm.l2_clip.threshold,
                    position_ids,
                    norm.log_scale.log_scaling_alpha,
                    norm.log_scale.log_scaling_n_floor,
                    transpose_bh=True,
                )
        return norm(states, position_ids).transpose(1, 2)

    return forward


def _key_value_projection_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, cache=None, conv_mask=None, cache_offset: int = 0, **kwargs):
        if not r3_subsystem_enabled("qkv_transpose"):
            return upstream(self, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        norm = self.norm
        if not _has_no_hooks(norm):
            return upstream(self, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        states = self.linear(hidden_states)
        states = self.sconv(
            states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        if (
            states.is_cuda
            and states.dtype in _SUPPORTED_DTYPES
            and states.dim() == 4
            and can_fuse_head_dim(self.head_dim)
        ):
            norm_fwd = type(norm).forward
            if r3_subsystem_enabled("qk_rel_clip") and getattr(norm_fwd, _IS_INKLING2_L2_CLIP_ATTR, False):
                return inkling2_l2_clip(states, None, norm.threshold, transpose_bh=True)
            if r3_subsystem_enabled("v_norm") and _is_plain_unweighted_norm(norm):
                return inkling2_unweighted_rms_norm(states, norm.eps, transpose_bh=True)
        return norm(states).transpose(1, 2)

    return forward


def _gated_output_projection_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            r3_subsystem_enabled("o_gate")
            and attn_output.is_cuda
            and hidden_states.is_cuda
            and attn_output.device == hidden_states.device
            and attn_output.dtype in _SUPPORTED_DTYPES
        ):
            gate_raw = self.gate_proj(hidden_states)
            if gate_raw.is_cuda and gate_raw.dtype in _SUPPORTED_DTYPES and gate_raw.shape == attn_output.shape:
                return self.linear(inkling2_sigmoid_gate(attn_output, gate_raw))
        return upstream(self, attn_output, hidden_states)

    return forward


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is not _router_forward:
        verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
        patch_layer_forward(router, _router_forward)
    block_residual = cls("BlockAttentionResidual")
    if block_residual.forward is _block_attention_residual_forward:
        return
    causal_lm = cls("ForCausalLM")
    conditional_gen = cls("ForConditionalGeneration")
    output_cls = cls("CausalLMOutputWithPast")
    swiglu = cls("SoftcappedSwiGLU")
    unweighted_norm = cls("UnweightedRMSNorm")
    l2_clip = cls("L2Clip")
    scaled_l2_clip = cls("ScaledL2Clip")
    log_scale = cls("LogScale")
    log_scaled_l2_clip = cls("LogScaledL2Clip")
    q_proj = cls("QueryProjection")
    kv_proj = cls("KeyValueProjection")
    gated_out = cls("GatedOutputProjection")
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "softcapped_swiglu": swiglu.forward,
        "causal_lm": causal_lm.forward,
        "conditional_gen": conditional_gen.forward,
        "unweighted_rms_norm": unweighted_norm.forward,
        "l2_clip": l2_clip.forward,
        "scaled_l2_clip": scaled_l2_clip.forward,
        "log_scale": log_scale.forward,
        "log_scaled_l2_clip": log_scaled_l2_clip.forward,
        "query_projection": q_proj.forward,
        "key_value_projection": kv_proj.forward,
        "gated_output_projection": gated_out.forward,
    }
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        block_residual.forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(upstream["causal_lm"], _CAUSAL_LM_PARAMETERS, "_causal_lm_forward")
    verify_upstream_parameters(
        upstream["conditional_gen"], _CONDITIONAL_GENERATION_PARAMETERS, "_conditional_generation_forward"
    )
    verify_upstream_parameters(
        upstream["unweighted_rms_norm"], ("self", "hidden_states"), "_unweighted_rms_norm_forward"
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(upstream["log_scale"], ("self", "hidden_states", "position_ids"), "_log_scale_forward")
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["query_projection"], ("self", "hidden_states", "position_ids"), "_query_projection_forward"
    )
    verify_upstream_parameters(
        upstream["key_value_projection"], _KV_PROJ_PARAMETERS, "_key_value_projection_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(block_residual, _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(swiglu, _softcapped_swiglu_forward(upstream["softcapped_swiglu"]))
    patch_layer_forward(causal_lm, _causal_lm_forward(upstream["causal_lm"], output_cls))
    patch_layer_forward(conditional_gen, _conditional_generation_forward(upstream["conditional_gen"], output_cls))
    patch_layer_forward(unweighted_norm, _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(l2_clip, _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(scaled_l2_clip, _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(log_scale, _log_scale_forward(upstream["log_scale"]))
    patch_layer_forward(log_scaled_l2_clip, _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(q_proj, _query_projection_forward(upstream["query_projection"]))
    patch_layer_forward(kv_proj, _key_value_projection_forward(upstream["key_value_projection"]))
    patch_layer_forward(gated_out, _gated_output_projection_forward(upstream["gated_output_projection"]))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(warm_inkling2_residuals)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
