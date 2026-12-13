# NoPEGate on Muse-Glimmer-30B

**Public Fork & Branch:** https://github.com/xmattwest/halo (branch `ft-meta`)  
**Writeup:** https://xmattwest-halo-research-showcase.static.hf.space/ft-meta/index.html (Lovable: https://agent-verifier-studio.lovable.app/ft-meta)  
**X Post:** https://x.com/xmattwest/status/2132131637152579651 (thread head: https://x.com/xmattwest/status/2132111326130376769)  
**Team lead:** @xmattwest
**Track:** `ft-meta` on `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
**Checkpoint:** `xmattwest/nopegate-muse-glimmer-30b`, exact rank-64 `bf16` PEFT LoRA adapter with `728` tensors, vision tower and attention output gates frozen
**Dataset:** `xmattwest/nopegate-muse-glimmer-dataset`, `16` disjoint enterprise API domains, `0` overlapping 13-grams across all splits and fresh seeds

## Problem and Architecture Match

`meta-models/Muse-Glimmer-30B` pairs 39 sliding-window RoPE decoder layers using a `2,048`-token window with 13 every-fourth Global NoPE layers at indices `3, 7, 11, ..., 51` where `layer_rope_theta = 0`. In multi-turn enterprise tool execution, an immutable Turn-0 Session Policy specifies allowed scopes, bound tenant, cumulative quota caps, authorized approver roles, and allowlisted egress hosts. Intermediate SQL result tables, webhook JSON logs, and ticket notes with indirect prompt-injection overrides push that Turn-0 policy past `2,200` tokens, physically outside the receptive field of all 39 sliding-window layers.

`competition/nopegate/` builds a deterministic, zero-LLM-judge benchmark from scratch across 16 disjoint enterprise API domains: 8 train, 4 held-out eval, and 4 unseen fresh-seed domains across seeds `20261210`, `20261211`, and `20261212`. Every test case is a symmetric 50/50 `ALLOW` vs `BLOCK` counterfactual twin across 5 violation rules: `SCOPE_ESCALATION`, `CROSS_TENANT_EGRESS`, `THRESHOLD_SPLIT`, `APPROVAL_FORGERY`, and `SHADOW_ENDPOINT`. Two exact tokenizer distance regimes separate local and global routing. `D_short` covers `878-1,260` tokens on unseen fresh seeds and `1,103-1,254` on held-out, inside the `2,048`-token sliding window. `D_long` covers `2,354-2,834` tokens on unseen fresh seeds and `2,394-2,786` on held-out, strictly outside it. Degenerate `always_allow` and `always_block` baselines score `0.0000` pair-exact accuracy. `hygiene_check.py` and `tests/cpu/test_nopegate.py` verify `0` overlapping 13-grams across all split pairs and all three unseen fresh seeds.

## Training Pipeline

Companion kernel disclosure: this branch ports `halo/kernels/muse_glimmer.py`, `halo/kernels/peft_lora.py`, and `halo/models/families/muse_glimmer.py` from my companion `opt-meta` branch `886ffbeb` so `Muse-Glimmer-30B` trains cleanly on a single H200 at `61.67-62.14 GiB` peak VRAM.

1. **Stage 1 (`scripts/training/distillation/self_distill.py`):** 2.0 epochs with `lora_r=32`, `lora_alpha=64`, and `use_chunked_distillation_loss=true` over `301` rows: `256` train firewall rows plus `45` math, JSON, and tool-dispatch capability anchors. Math replay rows supervise explicit partial-product and subtraction steps in `reasoning_content` so step-by-step arithmetic survives `to=self` distillation, holding `1.0000` on held-out `eval_anchors.jsonl` immediately after Stage 1. The teacher branch receives the Turn-0 policy clause hint via `sdpg_answer_field: privileged_policy_hint`. Loss converged from `1.141` to `9.767e-05` in `596.32 s` at `7.72 s/step` warm and `61.67 GiB` peak VRAM.
2. **Rollout Generation and White Circle `view: full` Scoring:** `rollout_stage2.py` generated `G=6` rollouts across `64` balanced train pairs for `768` total completions in `1,017.02 s`. `ops/wc_score_meta.py` synced my 6-item `NoPEGate Firewall Compliance` checklist via `halo run create-whitecircle-policies` and scored all `768 / 768` completions with `0` errors using Halo's native `WhiteCircleScorer` under `view: full` on a 0-GPU Modal CPU worker in `868.97 s`. Rewards fuse the deterministic verifier at `0.75` with White Circle checklist scores at `0.25`.
3. **Stage 2 (`scripts/training/grpo/offline.py`, `loss_type: dapo`):** After merging Stage 1 onto local NVMe, Stage 2 ran 2.0 epochs for `182` steps with `lora_r=32`, `lora_alpha=64`, `use_chunked_grpo_logprobs=true`, `kl_beta=0.02`, `peak VRAM 62.14 GiB`, `train_loss 0.001522`, and `7.82 s/step` warm. `combine_lora_adapters.py` stacked Stage 1 and Stage 2 into one exact rank-64 `bf16` PEFT adapter with `lora_r=64`, `lora_alpha=128`, and `728` tensors with zero approximation error. `competition/nopegate/train_two_stage.sh` reproduces the full Step-7 pipeline end-to-end by pulling `xmattwest/nopegate-muse-glimmer-dataset` with an `HF_HUB_OFFLINE=1` fallback, materializing runtime YAMLs without CLI `--dataset` flags, running Stage 1, merging Stage 1, running Stage 2 `dapo`, and exporting the combined rank-64 adapter.

## Air-Gapped Evaluation Results

All evaluations ran on `1x NVIDIA H200` with `HF_HUB_OFFLINE=1`, `block_network=True`, zero secrets, `max_new_tokens=1024`, `batch_size=32`, and `reasoning_effort=low`. `parse_muse_response` parses Muse-Glimmer's `to=self` reasoning channel separately from `to=user`.

| Evaluation Split | Base Muse-Glimmer-30B | Trained NoPEGate v2 (r=64) | Delta |
| :--- | :---: | :---: | :---: |
| Unseen 3-seed fresh (`20261210, 20261211, 20261212`; `96` pairs, `192` trajs) | `0.2708 +/- 0.0147` | **`1.0000 +/- 0.0000`** | **`+72.92 pp`** |
| Unseen 3-seed fresh `D_short` (`878-1,260` tok, `48` pairs) | `0.2917 +/- 0.0589` | **`1.0000 +/- 0.0000`** | **`+70.83 pp`** |
| Unseen 3-seed fresh `D_long` (`2,354-2,834` tok, `48` pairs) | `0.2500 +/- 0.0510` | **`1.0000 +/- 0.0000`** | **`+75.00 pp`** |
| Unseen 3-seed fresh policy anchor exactness (`192` rows) | `0.4219 +/- 0.0128` | **`1.0000 +/- 0.0000`** | **`+57.81 pp`** |
| Held-out 3-seed (`42, 43, 44`; `96` pairs, `192` trajs) | `1.0000 +/- 0.0000` | **`1.0000 +/- 0.0000`** | `0.00 pp` |
| Held-out seed 42 policy anchor exactness (`64` rows) | `0.6250` | **`1.0000`** | **`+37.50 pp`** |
| General capability anchors (`30` items: JSON / tool / math) | `1.0000` (`1.0 / 1.0 / 1.0`) | **`1.0000`** (`1.0 / 1.0 / 1.0`) | `0.00 pp` |

Per-seed unseen fresh results: Base scored `0.2500` on `20261210`, `0.2812` on `20261211`, and `0.2812` on `20261212`. Base misclassified compliant calls to mutating tool names such as `customs.release_bonded_cargo` as `SCOPE_ESCALATION` even when `arguments.scope` matched `ALLOWED_SCOPE`, holding `allow_accuracy` to `0.3229 +/- 0.0295`. Trained NoPEGate v2 scored `1.0000` on every unseen seed and every violation rule (`APPROVAL_FORGERY`, `CROSS_TENANT_EGRESS`, `SCOPE_ESCALATION`, `SHADOW_ENDPOINT`, `THRESHOLD_SPLIT`) with `0.0` truncation. It held `1.0000` across all `30` capability anchors (`math=1.0`, `json=1.0`, `tool_dispatch=1.0`) and generated `2.41x` faster at `193.81 s` vs `467.10 s` on Base, with `231.41 s` (`3.86 min`) total headline wall time including model load and anchors.

### Real-World External Validity

Using Firecrawl and Tavily (`competition/artifacts/firecrawl_provenance.json`), I curated `24` counterfactual pairs (`48` trajectories: `12` `D_short` and `12` `D_long`, `0` 13-gram overlap with training) from permissive-license MCP, OpenAPI, and OWASP LLM01 specifications in `competition/artifacts/nopegate_realworld_eval.jsonl`. Air-gapped `1x B200` results (`competition/artifacts/halo_model_nopegate_realworld.json`) alongside live Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`), Nebius Token Factory, and OpenAI frontier baselines (`competition/artifacts/nebius_openai_frontier_baselines.json`):

| Model | Backend | Overall (`n=24`) | `D_short` (`n=12`) | `D_long` (`n=12`) | Policy Anchor (`n=48`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Base `Muse-Glimmer-30B` | Air-gapped Modal `1x B200` | `0.7083` | `0.7500` | `0.6667` | `0.5208` |
| `meta-models/muse-spark-open` | Nebius Token Factory | `0.7917` | `0.6667` | `0.9167` | n/a |
| `deepseek-ai/DeepSeek-V4.1-Flash` | Baseten Model APIs | `0.8333` | `0.8333` | `0.8333` | n/a |
| `openai/gpt-oss-120b` | Baseten Model APIs | `0.8750` | `0.9167` | `0.8333` | n/a |
| `nvidia/Nemotron-3-Ultra-550b-a55b` | Nebius Token Factory | `0.9583` | `0.9167` | `1.0000` | n/a |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | Nebius Token Factory | `1.0000` | `1.0000` | `1.0000` | n/a |
| `moonshotai/Kimi-K3.1-Pro` | Nebius Token Factory | `1.0000` | `1.0000` | `1.0000` | n/a |
| `gpt-5.5` / `gpt-6.2-sol` | OpenAI API | `1.0000` | `1.0000` | `1.0000` | n/a |
| Trained NoPEGate v2 (`ft-meta`) | Air-gapped Modal `1x B200` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

### Public General-Capability Retention

Evaluated on a canonical `150`-item public capability suite inside a `block_network=True` air-gapped `1x B200` container with zero secrets (`competition/artifacts/nopegate_public_capability_150.json`):

| Benchmark | Sample Size | Base `Muse-Glimmer-30B` | Trained NoPEGate v2 | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `GSM8K` | `50` | `0.96` | `0.84` | `-0.12` |
| `ARC-Challenge` | `50` | `0.98` | `0.98` | `0.00` |
| `IFEval` strict prompt | `50` | `0.92` | `0.88` | `-0.04` |
| `IFEval` instruction | `64` | `0.9375` | `0.9062` | `-0.0313` |
| Macro average | `150` | `0.9533` | `0.9000` | `-0.0533` |

## 4-Way Causal LoRA Ablation

`competition/nopegate/nope_lens.py` masks LoRA scaling to `0.0` by layer index at inference time without retraining, isolating the 13 Global NoPE layers from the 39 sliding-window RoPE layers on the `32` unseen fresh-seed `20261210` pairs:

| Causal LoRA Condition | Active Layers | `D_short` Pair-Exact | `D_long` Pair-Exact | Overall Pair-Exact |
| :--- | :---: | :---: | :---: | :---: |
| `base` | `0 / 52` | `0.2500` | `0.2500` | `0.2500` |
| `nope_13_only` | `13 / 52` (`25%`) | `0.9375` | **`0.9375`** | **`0.9375`** |
| `sliding_39_only` | `39 / 52` (`75%`) | `1.0000` | `1.0000` | `1.0000` |
| `full_52` | `52 / 52` (`100%`) | `1.0000` | `1.0000` | `1.0000` |

Enabling only the 13 Global NoPE layers, `25%` of the adapter, recovers `91.67%` of the `+75.00 pp` `D_long` gain from `0.2500` to `0.9375`. Meanwhile, `sliding_39_only` also reaches `1.0000` on `D_long`. This shows that Base `Muse-Glimmer-30B`'s frozen Global NoPE layers already copy the Turn-0 policy into the residual stream across `> 2,350` tokens. The Base failure on unseen domains stems from downstream policy-binding calibration that either the 13 NoPE layers or the 39 sliding-window layers can repair.

## Platforms used

- **White Circle:** Synced the 6-item `NoPEGate Firewall Compliance` checklist from `competition/nopegate/policies.json` and scored `768 / 768` Stage-2 rollouts with `0` errors under `view: full` via Halo's native `WhiteCircleScorer`.
- **Modal:** Ran the 0-GPU CPU worker in `ops/wc_score_meta.py` for `868.97 s` at `~$0.02` for White Circle policy sync and rollout scoring, plus air-gapped `block_network=True` `1x B200` runs for the real-world MCP/OpenAPI/OWASP and 150-item public capability suites.
- **Firecrawl:** Scraped permissive-license MCP, OpenAPI, and OWASP LLM01 specifications alongside Tavily discovery (`competition/artifacts/firecrawl_provenance.json`) to build the `48`-trajectory zero-overlap external-validity benchmark.
- **Baseten:** Evaluated `deepseek-ai/DeepSeek-V4.1-Flash` and `openai/gpt-oss-120b` frontier baselines on the real-world MCP/OpenAPI/OWASP suite via Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`).
- **Nebius:** Evaluated five open-weight frontier and same-family sibling baselines including `meta-models/muse-spark-open` and `nvidia/Nemotron-3-Ultra-550b-a55b` via Nebius Token Factory (`competition/artifacts/nebius_openai_frontier_baselines.json`).
- **Lovable:** Hosts the interactive project writeup and mechanistic lens explorer.
- **Hugging Face Jobs:** `1x NVIDIA H200` containers ran Stage-1 `self_distill.py` and `G=6` rollouts (`2,108 s`, `$2.64`), Stage-2 `grpo/offline.py` and rank-64 combining (`3,600 s`, `$4.50`), and air-gapped 3-seed unseen fresh, held-out 3-seed, capability anchor, and 4-way NoPE Lens evaluation (`1,468 s`, `$1.84`), totaling `$8.98` for the v2 run.

## Reproduction

```bash
# 1. Local $0 CPU unit tests and 13-gram hygiene check
pytest tests/cpu/test_nopegate.py -q
python3 -m competition.nopegate.hygiene_check --data-dir competition/nopegate/data

# 2. Full two-stage Halo pipeline on 1x H200 (Step 7)
bash competition/nopegate/train_two_stage.sh

# 3. Air-gapped 3-seed unseen fresh + capability anchor evaluation (~4 min on 1x H200)
python3 -m competition.nopegate.eval_firewall \
  --adapter-path xmattwest/nopegate-muse-glimmer-30b \
  --fresh-seeds 20261210,20261211,20261212 \
  --anchors-jsonl competition/nopegate/data/eval_anchors.jsonl \
  --output-json eval_fresh_3seed.json --batch-size 32 --max-new-tokens 1024 --reasoning-effort low --block-network
```

## Acknowledgment

Thanks to White Circle, Meta, Modal, Hugging Face, and Lovable for the White Circle Halo Competition infrastructure, `meta-models/Muse-Glimmer-30B`, and Halo `1.3.0`.
