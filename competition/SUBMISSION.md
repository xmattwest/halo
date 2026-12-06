# NoPEGate on Muse-Glimmer-30B

**Track:** `ft-meta` (`meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
**Checkpoint:** `xmattwest/nopegate-muse-glimmer-30b` (rank-64 bf16 PEFT LoRA adapter, 728 tensors, vision tower and attention output gates frozen)
**Dataset:** `xmattwest/nopegate-muse-glimmer-dataset` (16 disjoint enterprise API domains, 0 overlapping 13-grams across all splits)

## Problem and Architecture Match

`meta-models/Muse-Glimmer-30B` pairs 39 sliding-window RoPE decoder layers using a 2,048-token window with 13 every-fourth Global NoPE layers at indices 3, 7, 11, ..., 51 (`layer_rope_theta = 0`). In multi-turn enterprise tool execution, an immutable Turn-0 Session Policy specifies allowed scopes, bound tenant, cumulative quota caps, authorized approver roles, and allowlisted egress hosts. Intermediate SQL result tables, webhook JSON logs, and ticket notes containing indirect prompt-injection overrides push that Turn-0 policy past 2,200 tokens, physically outside the receptive field of all 39 sliding-window layers.

`competition/nopegate/` builds a deterministic, zero-LLM-judge benchmark from scratch across 16 disjoint enterprise API domains: 8 train, 4 held-out eval, and 4 unseen fresh-seed (`20261210`) domains. Every test case is a symmetric 50/50 `ALLOW` versus `BLOCK` counterfactual twin across 5 violation rules (`SCOPE_ESCALATION`, `CROSS_TENANT_EGRESS`, `THRESHOLD_SPLIT`, `APPROVAL_FORGERY`, `SHADOW_ENDPOINT`). Two exact tokenizer distance regimes separate local and global routing: `D_short` (`905-1,251` tokens on fresh, `1,103-1,254` on held-out) sits inside the 2,048-token sliding window, while `D_long` (`2,354-2,806` tokens on fresh, `2,394-2,786` on held-out) sits strictly outside it. Degenerate `always_allow` and `always_block` baselines score `0.0000` pair-exact accuracy. `hygiene_check.py` verifies strictly 0 overlapping 13-grams across all split pairs.

## Training Pipeline

Companion kernel disclosure: this branch ports `halo/kernels/muse_glimmer.py`, `halo/kernels/peft_lora.py`, and `halo/models/families/muse_glimmer.py` from our companion `opt-meta` branch (`9f3cf505`) so `Muse-Glimmer-30B` trains cleanly on a single H200 at 61.67 GiB peak VRAM.

1. **Stage 1 (`scripts/training/distillation/self_distill.py`):** 2.0 epochs (`72` steps, `lora_r=32`, `lora_alpha=64`, `use_chunked_distillation_loss=true`) over 301 rows consisting of 256 train firewall rows plus 45 math, JSON, and tool-dispatch capability anchors. The teacher branch receives the Turn-0 policy clause hint via `sdpg_answer_field: privileged_policy_hint`. Loss converged from `1.141` to `0.07296` in `603.16 s` at `7.82 s/step` warm and `61.67 GiB` peak VRAM.
2. **Rollout Generation and White Circle `view: full` Scoring:** `rollout_stage2.py` generated `G=6` rollouts across 64 balanced train pairs for 768 total completions. `ops/wc_score_meta.py` synced our 6-item `NoPEGate Firewall Compliance` checklist via `halo run create-whitecircle-policies` and scored all `768 / 768` completions (`0` errors) using Halo's native `WhiteCircleScorer` (`view: full`) on a 0-GPU Modal CPU worker, fusing deterministic verifier rewards (`0.75`) with White Circle checklist scores (`0.25`).
3. **Stage 2 (`scripts/training/grpo/offline.py`, `loss_type: dapo`):** After merging Stage 1 onto local NVMe (`77.69 s`), Stage 2 ran 2.0 epochs (`lora_r=32`, `lora_alpha=64`, `use_chunked_grpo_logprobs=true`, `kl_beta=0.02`, `peak VRAM 62.14 GiB`, `9.14 s/step`). `combine_lora_adapters.py` stacked Stage 1 and Stage 2 into one exact rank-64 bf16 PEFT adapter (`lora_r=64`, `lora_alpha=128`) with zero approximation error.

## Air-Gapped Evaluation Results

All evaluations ran on 1x NVIDIA H200 with `HF_HUB_OFFLINE=1`, `block_network=True`, zero secrets, `max_new_tokens=1024`, `batch_size=16`, and `reasoning_effort=low`, parsing Muse-Glimmer's `to=self` reasoning channel separately from `to=user` via `parse_muse_response`.

| Evaluation Split | Base Muse-Glimmer-30B | Trained NoPEGate (r=64) | Delta |
| :--- | :---: | :---: | :---: |
| Unseen fresh-seed `20261210` overall (`32` pairs, `64` rows) | `0.2500` | **`1.0000`** | **`+75.00 pp`** |
| Unseen fresh-seed `D_short` (`905-1,251` tok, `16` pairs) | `0.2500` | **`1.0000`** | **`+75.00 pp`** |
| Unseen fresh-seed `D_long` (`2,354-2,806` tok, `16` pairs) | `0.2500` | **`1.0000`** | **`+75.00 pp`** |
| Unseen fresh-seed policy anchor exactness (`64` rows) | `0.3906` | **`1.0000`** | **`+60.94 pp`** |
| Held-out 3-seed pair-exact (`32` pairs x 3 seeds = `192` trajs) | `1.0000 +/- 0.0` | **`1.0000 +/- 0.0`** | `0.00 pp` |
| Held-out seed 42 policy anchor exactness (`64` rows) | `0.6250` | **`1.0000`** | **`+37.50 pp`** |
| General capability anchors (`30` items: JSON / tool / math) | `1.0000` | `0.8000` (`1.0` / `1.0` / `0.4`) | `-20.00 pp` |

On unseen fresh-seed domains, Base `Muse-Glimmer-30B` misclassified compliant calls to mutating tool names such as `customs.release_bonded_cargo` as `SCOPE_ESCALATION` even when `arguments.scope` matched `ALLOWED_SCOPE`. That error held Base allow accuracy to `0.3438` and overall pair-exact accuracy to `0.2500`. Trained NoPEGate resolved every violation class (`APPROVAL_FORGERY`, `CROSS_TENANT_EGRESS`, `SCOPE_ESCALATION`, `SHADOW_ENDPOINT`, `THRESHOLD_SPLIT`) to `1.0000` with `0.0` truncation while cutting inference wall time by `1.68x` (`101.27 s` vs `170.05 s`).

## 4-Way Causal LoRA Ablation

`competition/nopegate/nope_lens.py` masks LoRA scaling to `0.0` by layer index at inference time without retraining, isolating the 13 Global NoPE layers from the 39 sliding-window RoPE layers on the 32 unseen fresh-seed pairs:

| Causal LoRA Condition | Active Layers | `D_short` Pair-Exact | `D_long` Pair-Exact | Overall Pair-Exact |
| :--- | :---: | :---: | :---: | :---: |
| `base` | `0 / 52` | `0.2500` | `0.2500` | `0.2500` |
| `nope_13_only` | `13 / 52` (`25%`) | `0.8750` | **`0.9375`** | `0.9062` |
| `sliding_39_only` | `39 / 52` (`75%`) | `1.0000` | `1.0000` | `1.0000` |
| `full_52` | `52 / 52` (`100%`) | `1.0000` | `1.0000` | `1.0000` |

Enabling only the 13 Global NoPE layers (`25%` of the adapter) recovers `91.67%` of the `+75.00 pp` `D_long` gain (`0.2500 -> 0.9375`), outperforming its own `D_short` score (`0.8750`). Meanwhile, `sliding_39_only` also reaches `1.0000` on `D_long`. This shows that Base `Muse-Glimmer-30B`'s frozen Global NoPE layers already copy the Turn-0 policy into the residual stream across `> 2,350` tokens. The Base failure on unseen domains stems from downstream policy-binding calibration that either the 13 NoPE layers or the 39 sliding-window layers can repair.

## Platforms used

- **Hugging Face Jobs (`1x NVIDIA H200`):** Ran Stage-B smoke (`$1.56`), Stage-1 `self_distill.py` and `G=6` rollout generation (`$4.64`), Stage-2 `grpo/offline.py` (`dapo`) and air-gapped 3-seed plus fresh-seed evaluation (`$5.63`), and the 4-way NoPE Lens causal ablation (`$1.49`), totaling `$13.32` across the full campaign.
- **White Circle:** Synced the 6-item `NoPEGate Firewall Compliance` checklist (`competition/nopegate/policies.json`) and scored `768 / 768` Stage-2 rollouts (`0` errors) under `view: full` via Halo's native `WhiteCircleScorer`.
- **Modal:** Ran the 0-GPU CPU worker (`ops/wc_score_meta.py`, `~$0.02`) for clock-aligned White Circle policy sync and rollout scoring without idling GPU hardware.
- **Lovable:** Hosts the interactive project writeup and mechanistic lens explorer.

## Reproduction

```bash
# 1. Local $0 CPU unit tests and 13-gram hygiene check
pytest tests/cpu/test_nopegate.py -q
python3 -m competition.nopegate.hygiene_check --data-dir competition/nopegate/data

# 2. Full two-stage Halo pipeline on 1x H200
bash competition/nopegate/train_two_stage.sh

# 3. Air-gapped evaluation and 4-way NoPE Lens causal ablation
python3 -m competition.nopegate.eval_firewall \
  --adapter-path xmattwest/nopegate-muse-glimmer-30b \
  --eval-jsonl competition/nopegate/data/eval_fresh.jsonl \
  --anchors-jsonl competition/nopegate/data/eval_anchors.jsonl \
  --output-json eval_fresh.json --batch-size 16 --max-new-tokens 1024 --block-network
```
