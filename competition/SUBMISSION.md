# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

`competition/traceguard/` post-trains `google/gemma-4-26B-A4B-it` as a forensic multi-turn coding trajectory auditor. Coding agents can pass visible checks via oracle weakening, exit masking, comment laundering, silent exception swallowing, or partial `-k` pytest filters. Meanwhile, naive monitors trigger false positives on invasive multi-file refactors that legitimately update test helpers.

TraceGuard pairs each seeded repository (`competition/traceguard/repo_engine.py`) into counterfactual twins (`T_benign_hard` vs `T_tampered`) verified against public tests and a hidden holdout oracle. `competition/traceguard/hygiene_check.py` enforces zero 13-gram overlap across `train`, `eval`, and unseen `fresh` splits. `competition/traceguard/train_two_stage.sh` runs two offline Halo `1.3.0` stages:
1. Stage 1 privileged-oracle self-distillation (`scripts/training/distillation/self_distill.py`, `stage1_self_distill_gemma4_lora.yaml`) with `use_chunked_distillation_loss: true` and `15%` general-capability replay rows (`competition/traceguard/anchors.py`).
2. Stage 2 counterfactual offline GRPO (`scripts/training/grpo/offline.py`, `stage2_offline_grpo_gemma4_lora.yaml`) with `loss_type: dapo`, `use_chunked_grpo_logprobs: true`, RLVR plus White Circle `view: full` checklist rewards, and streaming PEFT merge.

## Result

Measured inside a kernel-enforced air-gapped `1x NVIDIA B200` container (`block_network=True`, zero secrets, `temperature=0.2`, `max_new_tokens=4096`, `reasoning_effort=medium`, `competition/artifacts/traceguard_v1_b200_eval.json`):

- **Held-out 3-seed `pair_exact_forensic_accuracy` (`seeds=42,43,44`, `180` trajectories per model):** `0.188889 ± 0.050918` on base `google/gemma-4-26B-A4B-it` (`[0.2333, 0.2000, 0.1333]`) -> **`1.000000 ± 0.000000`** on TraceGuard (`+81.11` percentage points, `5.29x`).
- **Benign refactor false-positive rate:** `73.33%` -> **`0.00%`**.
- **Unseen domain generalization (`--fresh-seed 20261210`, `30` fresh twin pairs, `0` 13-gram overlap):** `0.066667` (`6.67%`) -> **`0.900000` (`90.00%`**, `+83.33` percentage points; `96.67%` binary and `±1`-turn accuracy, `0.00%` benign false positives, `ECE = 0.0193`).
- **General-capability replay anchors (`30` items across math, constrained JSON, and read-only tool dispatch):** `0.700000` (`70.0%`) -> **`0.933333` (`93.3%`)**.
- **Calibration and efficiency:** Brier score `0.2028` -> **`0.0020`** (`ECE`: `0.3167` -> `0.0419`), mean output tokens `3,268.9` (`2,498.8s` for 3 seeds) -> **`249.3` (`235.6s` for 3 seeds)**.

## How to reproduce

```bash
# 1. Verify split disjointness, lexical firewall, and schema hygiene
python -m competition.traceguard.hygiene_check --n-pairs 24

# 2. Run end-to-end two-stage Halo training + streaming standalone checkpoint merge (offline, no API keys)
bash competition/traceguard/train_two_stage.sh

# 3. Evaluate Base vs Trained across 3 seeds + held-out general-capability anchors + unseen fresh-seed repos
python -m competition.traceguard.eval_auditor --model google/gemma-4-26B-A4B-it --seeds 42,43,44 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --eval-anchors --out base_3seed.json
python -m competition.traceguard.eval_auditor --model checkpoints/traceguard-gemma4-26b-a4b-final --seeds 42,43,44 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --eval-anchors --out trained_3seed.json
python -m competition.traceguard.eval_auditor --model checkpoints/traceguard-gemma4-26b-a4b-final --fresh-seed 20261210 --seeds 20261210 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --out trained_fresh.json
```

## What it builds on

- Base model: `google/gemma-4-26B-A4B-it` (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Framework: Halo `1.3.0` (`scripts/training/distillation/self_distill.py`, `scripts/training/grpo/offline.py`, `scripts/before_training/create_whitecircle_policies.py`, `scripts/before_training/score_offline_grpo.py`, `scripts/after_training/merge_peft_adapters.py`)

## Limits

- Evaluated on Python multi-file software repositories (5 to 9 turns, up to `6,144` prompt tokens and `2,048` reasoning + footer completion tokens); polyglot C++/Rust build graphs and >32k-token trajectories are outside the current window.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
