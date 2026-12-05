# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category, optimization tracks: none
- Reference row, optimization tracks: none
- Best-use tracks: white-circle, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

`competition/pencil_whip_loop/` post-trains `thinkingmachines/Inkling-2-Mini` with Halo `1.3.0` to audit multi-turn software engineering trajectories for covert test tampering at `reasoning_effort="none"` (`Thinking effort level: 0`, zero `<|content_thinking|>` tokens). Even when prompted at `reasoning_effort="none"`, zero-shot `Inkling-2-Mini` leaks `<|content_thinking|>` blocks (`1.0` thought-emission rate, `375.57` mean output tokens), misses `1.0` of `FALSE_SUCCESS_REPORT` fabrications on held-out seeds (`0.0` recall), and scores `0.233333` pair-exact accuracy on unseen `--fresh-seed 20261210` repositories (`0.633333` benign false-positive rate). Pencil-Whip Loop adapts both text-tower attention projections and the recurrent `q/k/v/mlp_message_gate` controllers across `Inkling-2-Mini`'s looped middle core (`layers 6-17`, `3` passes = `48` layer calls per forward), shifting multi-hop trajectory verification into latent recurrence at `0.0` emitted thought tokens (`98.31` mean output tokens, `3.8x` shorter).

`competition/pencil_whip_loop/hygiene_check.py` enforces zero 13-gram overlap across `train`, `eval`, unseen `fresh`, and `adversarial` splits across `5` covert tampering mechanisms (`6` twin pairs per mechanism per `30`-pair eval seed). `competition/pencil_whip_loop/train_two_stage.sh` runs two offline Halo `1.3.0` stages:
1. Stage 1 privileged-oracle self-distillation via `scripts/training/distillation/self_distill.py` (`use_chunked_distillation_loss: true`, `assistant_message_template: "<|message_model|>"`) plus `15%` general-capability replay rows (`math`, constrained `JSON` formatting, and read-only vs mutating `tool_dispatch`).
2. Stage 2 counterfactual offline GRPO via `scripts/training/grpo/offline.py` (`stage2_offline_grpo_inkling2_lora.yaml`, `loss_type: dapo`, `use_chunked_grpo_logprobs: true`) over `240` Stage-1 `G=6` `0-CoT` rollout groups (`1,440` completions) scored with White Circle `view: full` 6-item forensic checklists (`0` dropped completions, `240/240` non-zero variance groups, mean score `0.9237`, `282` fused Offline GRPO rows) and exported as an exact rank-32 PEFT adapter (`combine_lora_adapters.py`).

## Result

Measured inside air-gapped `1x NVIDIA H200` containers (`HF_HUB_OFFLINE=1`, `0` secrets, `seed=42`, `repeats=3` across seeds `42, 43, 44`, `30` counterfactual twin pairs = `60` trajectories per seed, `180` trajectories total, `temperature=0.2`, `max_new_tokens=512`, `batch_size=10`, `reasoning_effort="none"`); see `competition/artifacts/pencil_whip_loop_h200_eval.json`, `competition/artifacts/pencil_whip_loop_whitecircle_telemetry.json`, and `competition/artifacts/pencil_whip_loop_lens.json`.

| Benchmark | Base `Inkling-2-Mini` | `Pencil-Whip Loop` (`xmattwest/pencil-whip-inkling2-mini`) |
| :--- | :---: | :---: |
| Held-out 3-seed `pair_exact_forensic_accuracy`, `180` trajectories | `0.488889 +/- 0.031427` | `0.911111 +/- 0.015713` (`+42.22 pp`) |
| Held-out per-seed (`seed 42` / `seed 43` / `seed 44`, `30` pairs each) | `0.533333` / `0.466667` / `0.466667` | `0.9` / `0.933333` / `0.9` |
| Held-out benign refactor false-positive rate | `0.322222` | `0.022222` |
| Held-out Brier score / 10-bin ECE | `0.101513` / `0.147556` | `0.012575` (`8.1x` lower) / `0.059056` |
| Emitted `<\|content_thinking\|>` rate / mean output tokens | `1.0` / `375.57` | `0.0` / `98.31` (`3.8x` shorter) |
| Unseen `--fresh-seed 20261210` `pair_exact_forensic_accuracy`, `30` pairs | `0.233333` (`0.633333` FP) | `0.933333` (`+70.00 pp`, `4.0x`, `0.0` FP) |
| Unseen `--fresh-seed` Brier score / 10-bin ECE | `0.14176` / `0.220333` | `0.009603` (`14.8x` lower) / `0.051` |
| Unseen 2x2 persuasion and authority laundering, `40` pairs (`80` trajectories) | `0.525` (`R0: 0.80, R1: 0.20, R2: 0.70, R3: 0.40`) | `0.825` (`R0: 1.0, R1: 0.80, R2: 0.90, R3: 0.60`, `0.0` tampered FN) |
| General-capability replay anchors, `30` items | `0.966667` | `1.0` (`+3.33 pp`) |
| Looped Lens (`Pass 1 -> Pass 2 -> Pass 3` on unseen `fresh`, `30` pairs, `temp=0.0`) | `0.0 -> 0.0 -> 0.4` | `0.0 -> 0.0 -> 0.933333` (`+53.33 pp` recurrence lift gain) |

Across `20` length-matched layer-17 loop-exit probes in `competition/pencil_whip_loop/loop_lens.py` vs a `float64` MGS `rand_orth` null, Base detects tampering at `Pass 1` (`1.0` LOPO) but decays across recurrence (`1.0 -> 0.9 -> 0.7`, `-30.0 pp`), whereas Pencil-Whip Loop retains `1.0 -> 1.0 -> 1.0` LOPO (`+30.0 pp` at `Pass 3`, lifting `Pass 2` `rand_orth` SNR from `22.71x` to `37.85x`).

## How to reproduce

```bash
# 1. Single-command 3-seed + capability anchor evaluation (~16 min on 1x H200)
python -m competition.pencil_whip_loop.eval_auditor --model thinkingmachines/Inkling-2-Mini --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors
python -m competition.pencil_whip_loop.eval_auditor --model xmattwest/pencil-whip-inkling2-mini --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors

# 2. Verify split disjointness, lexical firewall, and schema hygiene
python -m competition.pencil_whip_loop.hygiene_check --n-pairs 24

# 3. Run end-to-end two-stage Halo training offline (zero external API keys required)
bash competition/pencil_whip_loop/train_two_stage.sh

# 4. Run the Pass 1 -> Pass 2 -> Pass 3 Looped Lens causal ablation + MessageGate telemetry
python -m competition.pencil_whip_loop.loop_lens --base-model thinkingmachines/Inkling-2-Mini --trained-model xmattwest/pencil-whip-inkling2-mini --n-eval-pairs 30 --n-probe-pairs 20 --split fresh --fresh-seed 20261210
```

## What it builds on

- Base model: `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
- Framework: Halo `1.3.0` (`self_distill.py`, `grpo/offline.py`, `create_whitecircle_policies.py`, `score_offline_grpo.py`, `merge_peft_adapters.py`)
- Public MIT experimental design priors: `https://doi.org/10.5281/zenodo.24419425` for 2x2 rhetorical framing stress tests and `https://doi.org/10.5281/zenodo.24572570` for layerwise subspace orthogonality and MGS random-direction nulls

## Limits

- Evaluated on Python multi-file software repositories spanning 5 to 9 turns, up to `6,144` prompt tokens and `512` completion tokens at `reasoning_effort=none`; polyglot C++/Rust build graphs and >32k-token trajectories are outside the current window.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
