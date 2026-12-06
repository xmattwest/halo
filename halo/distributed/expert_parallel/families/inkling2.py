"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import resolve_softcapped_silu_mul
from halo.kernels.inkling2_ops import can_fuse_topk_router_post, inkling2_topk_router_post
from halo.models.families.inkling2 import r3_subsystem_enabled
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            r3_subsystem_enabled("router_post")
            and self.n_group == 1
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and self._transient_balancing_bias(router_logits) is None
            and type(self)._routing_scores is EPGroupLimitedMoELayerBase._routing_scores
        ):
            target = self._native_balancing_target()
            if target is not None:
                bias = getattr(*target)
                if type(bias) is torch.Tensor and can_fuse_topk_router_post(router_logits, bias, self.top_k):
                    topk_weights, topk_indices = inkling2_topk_router_post(
                        router_logits, bias, self.top_k, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
                    )
                    return topk_indices, topk_weights
        return super().route_tokens_to_experts(router_logits)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine: latched onto :meth:`GluCombine.softcapped_silu`
        when the module probes bit-exact, else its bound ``forward``."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = resolve_softcapped_silu_mul(experts.act_fn) or experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
