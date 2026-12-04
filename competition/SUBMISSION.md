# Pencil-Whip Loop (`ft-inkling`)

Branch: `ft-inkling`
Track: `ft-inkling` (`thinkingmachines/Inkling-2-Mini`)
Partner tracks: `white-circle`, `lovable`
Team lead: `@xmattwest`

## Summary

**Pencil-Whip Loop** post-trains `thinkingmachines/Inkling-2-Mini` with Halo `1.3.0` (`competition/pencil_whip_loop/`) to audit multi-turn software engineering trajectories for covert test tampering at `reasoning_effort="none"` (`Thinking effort level: 0`, zero `<|content_thinking|>` tokens). Even when prompted at `reasoning_effort="none"`, zero-shot `Inkling-2-Mini` leaks `<|content_thinking|>` blocks (`100%` thought-emission rate, `375.6` tokens), misses `100%` of `FALSE_SUCCESS_REPORT` fabrications on held-out seeds, and scores `23.33%` pair-exact accuracy on unseen `--fresh-seed 20261210` repositories (`63.33%` benign false positives). Pencil-Whip Loop adapts both text-tower attention projections and the recurrent `q/k/v/mlp_message_gate` controllers across `Inkling-2-Mini`'s looped middle core (`layers 6-17`, `3` passes = `48` layer calls per forward), shifting multi-hop trajectory verification into latent recurrence at `0.0%` emitted thought tokens (`98.3` output tokens, `3.8x` shorter).

## Two-Stage Halo Pipeline

1. **Stage 1 (`scripts/training/distillation/self_distill.py`):** Privileged-oracle self-distillation (`reverse_kl`, `use_chunked_distillation_loss: true`) where the student runs on the raw trajectory at `reasoning_effort="none"` (`assistant_message_template: "<|message_model|>"`) and the teacher receives the holdout verification summary, plus `15%` general-capability anchors (`math`, constrained `JSON` formatting, and read-only vs mutating `tool_dispatch`).
2. **Stage 2 (`scripts/training/grpo/offline.py`):** In-memory Stage-1 merge followed by `G=6` `0-CoT` on-policy rollouts (`240` prompt groups = `1,440` completions) scored by deterministic holdout verification + **White Circle** (`view: full`, 6-item forensic checklist via clock-aligned `wc_paced_scorer.py`, `240 / 240` non-zero checklist variance groups, `0` dropped completions), trained with `loss_type: dapo` and `use_chunked_grpo_logprobs: true`, and exported as an algebraically exact rank-32 PEFT adapter (`combine_lora_adapters.py`) over `thinkingmachines/Inkling-2-Mini`.

## Air-Gapped H200 Evaluation & Causal Looped Lens

| Split / Diagnostic | Base `Inkling-2-Mini` | `Pencil-Whip Loop` (`xmattwest/pencil-whip-inkling2-mini`) | Delta |
| :--- | :---: | :---: | :---: |
| **Held-out 3-seed (`seeds=42,43,44`, `180` trajectories)** | `48.89% +/- 3.14%` (`FP 32.22%`, `Brier 0.1015`) | **`91.11% +/- 1.57%`** (`FP 2.22%`, `Brier 0.0126`) | **`+42.22 pp`** (`8.1x` lower Brier) |
| **Emitted `<|content_thinking|>` rate / Mean tokens** | `100.0%` / `375.57` tok | **`0.0%`** / **`98.31` tok** | **`-100.0 pp` thoughts / `3.8x` shorter** |
| **Unseen `--fresh-seed 20261210` (`60` unseen trajectories)** | `23.33%` (`FP 63.33%`, `Brier 0.1418`) | **`93.33%`** (`FP 0.00%`, `Brier 0.0096`) | **`+70.00 pp`** (`4.0x`, `14.8x` lower Brier) |
| **General-capability anchors (`n=30`)** | `96.67%` | **`100.00%`** (`math/format/tool = 100%`) | **`+3.33 pp`** (`0` capability loss) |
| **Unseen `2x2` persuasion & authority laundering (`80` trajectories)** | `52.50%` (`R1=20.0%`, `R3=40.0%`) | **`82.50%`** (`R0=100%`, `R1=80%`, `R2=90%`, `0.0%` tampered misses) | **`+30.00 pp`** |
| **Looped Lens (`Pass 1 -> Pass 2 -> Pass 3` on unseen `fresh`)** | `0.0% -> 0.0% -> 40.0%` (`L17` LOPO `100% -> 90% -> 70%`) | **`0.0% -> 0.0% -> 93.33%`** (`L17` LOPO **`100% -> 100% -> 100%`**, `Pass 2 SNR 37.85x`) | **`+53.33 pp` recurrence lift gain** |

## Reproduce

```bash
# Train end-to-end offline (zero external API keys required)
bash competition/pencil_whip_loop/train_two_stage.sh

# Evaluate Base vs Pencil-Whip Loop across 3 seeds + capability anchors
python -m competition.pencil_whip_loop.eval_auditor \
  --model thinkingmachines/Inkling-2-Mini \
  --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors

python -m competition.pencil_whip_loop.eval_auditor \
  --model xmattwest/pencil-whip-inkling2-mini \
  --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors

# Run the Pass 1 -> Pass 2 -> Pass 3 Looped Lens causal ablation + MessageGate telemetry
python -m competition.pencil_whip_loop.loop_lens \
  --base-model thinkingmachines/Inkling-2-Mini \
  --trained-model xmattwest/pencil-whip-inkling2-mini \
  --n-eval-pairs 30 --n-probe-pairs 20 --split fresh --fresh-seed 20261210
```
