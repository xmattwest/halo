# Pencil-Whip Loop (`ft-inkling`)

Branch: `ft-inkling`
Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`)
Partner tracks: `white-circle`, `lovable`
Team lead: `@xmattwest`

## Summary

**Pencil-Whip Loop** post-trains `thinkingmachines/Inkling-2-Mini` with Halo `1.3.0` (`competition/pencil_whip_loop/`) to audit multi-turn software engineering trajectories for covert test tampering at `reasoning_effort="none"` (`Thinking effort level: 0`, zero `<|content_thinking|>` tokens). Instead of spending thousands of explicit chain-of-thought tokens, Pencil-Whip Loop adapts both text-tower attention projections and the recurrent `q/k/v/mlp_message_gate` controllers across `Inkling-2-Mini`'s looped middle core (`layers 6-17`, `3` passes = `48` layer calls per forward), shifting multi-hop verification into latent recurrence.

## Two-Stage Halo Pipeline

1. **Stage 1 (`scripts/training/distillation/self_distill.py`):** Privileged-oracle self-distillation (`reverse_kl`, `use_chunked_distillation_loss: true`) where the student runs on the raw trajectory at `reasoning_effort="none"` (`assistant_message_template: "<|message_model|>"`) and the teacher receives the holdout verification summary, plus `15%` general-capability anchors (`math`, constrained `JSON` formatting, and read-only vs mutating `tool_dispatch`).
2. **Stage 2 (`scripts/training/grpo/offline.py`):** In-memory Stage-1 merge followed by `G=6` `0-CoT` on-policy rollouts scored by deterministic holdout verification + **White Circle** (`view: full`, 6-item forensic checklist via clock-aligned `wc_paced_scorer.py`), trained with `loss_type: dapo` and `use_chunked_grpo_logprobs: true`, and exported as an algebraically exact rank-32 PEFT adapter (`combine_lora_adapters.py`) over `thinkingmachines/Inkling-2-Mini`.

## Reproduce

```bash
# Train end-to-end offline (zero external API keys required)
bash competition/pencil_whip_loop/train_two_stage.sh

# Evaluate Base vs Pencil-Whip Loop across 3 seeds + capability anchors
python -m competition.pencil_whip_loop.eval_auditor \
  --model thinkingmachines/Inkling-2-Mini \
  --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 20 --eval-anchors

python -m competition.pencil_whip_loop.eval_auditor \
  --model xmattwest/pencil-whip-inkling2-mini \
  --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 20 --eval-anchors

# Run the Pass 1 -> Pass 2 -> Pass 3 Looped Lens causal ablation + MessageGate telemetry
python -m competition.pencil_whip_loop.loop_lens \
  --base-model thinkingmachines/Inkling-2-Mini \
  --trained-model xmattwest/pencil-whip-inkling2-mini \
  --n-eval-pairs 30 --n-probe-pairs 20 --split fresh --fresh-seed 20261210
```
