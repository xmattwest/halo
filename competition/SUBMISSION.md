# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

`Inkling-2-Mini` runs 48 decoder layer calls per forward (`layers 6-17` looped three times), yet Halo 1.3.0 left its softcapped expert SwiGLU, multi-block and loop-message attention residuals, loop message gates, and `200,058`-column softcapped LM head on eager `fp32` paths. We added (1) packed in-place Triton `GluCombine.softcapped_silu` in `halo/kernels/fused_glu.py` latched on `EPInkling2MoELayer`, (2) fused Triton forward/backward kernels in `halo/kernels/inkling2_residual.py` for `BlockAttentionResidual`, `MessageAttentionResidual`, and `MessageGate` (eliminating `fp32` `[B, S, blocks+1, H]` HBM stacks), and (3) supervised-token chunked softcap linear cross-entropy in `halo/models/families/inkling2.py` (skipping masked prompt rows and removing `[B, S, 200058]` `fp32` logit and `tanh` planes). All optimizations are pre-warmed at load and preserve exact micro-batch digests and loss behavior.

## Result

<!-- Pending paired GPU measurement via scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu. -->

## How to reproduce

```bash
# Pending exact point command from compare.py run
```

## What it builds on

- Halo 1.3.0 (`halo/kernels/fused_glu.py` and Liger `liger_fused_linear_cross_entropy` shipped in the Halo image).

## Limits

- Supervised-token head fusion runs on training/loss-only forwards (`skip_logits` active); inference and explicit full-logits callers use the unmodified head path. GPU throughput sweep pending.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
