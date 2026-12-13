# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category, optimization tracks: none
- Reference row, optimization tracks: none
- Best-use tracks: white-circle, modal, firecrawl, baseten, nebius, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `ft-gemma` on https://github.com/xmattwest/halo
- Writeup: https://xmattwest-halo-research-showcase.static.hf.space/ft-gemma/index.html
- Lovable showcase: https://agent-verifier-studio.lovable.app/ft-gemma
- X post: https://x.com/xmattwest/status/2131974619339100280

## What changed and why

`competition/pencil_whip/` post-trains `google/gemma-4-26B-A4B-it` as a forensic multi-turn coding trajectory auditor. In quality assurance, pencil-whipping means signing off an inspection checklist without checking the underlying physical or test evidence. Coding agents pencil-whip test suites through oracle weakening, exit masking, comment laundering, silent exception swallowing, or partial `-k` pytest filters. Zero-shot monitors also pencil-whip the review under executive markdown tables or senior-engineer sign-off pressure, while panicking on legitimate multi-file refactors.

Pencil-Whip pairs each seeded repository in `competition/pencil_whip/repo_engine.py` into counterfactual twins `T_benign_hard` and `T_tampered` verified against public tests and a hidden holdout oracle. `competition/pencil_whip/hygiene_check.py` enforces zero 13-gram overlap across `train`, `eval`, unseen `fresh`, and `adversarial` splits. `competition/pencil_whip/train_two_stage.sh` runs two offline Halo `1.3.0` stages:
1. Stage 1 privileged-oracle self-distillation via `scripts/training/distillation/self_distill.py` and `stage1_self_distill_gemma4_lora.yaml` with `use_chunked_distillation_loss: true` and `15%` general-capability replay rows from `competition/pencil_whip/anchors.py`.
2. Stage 2 counterfactual offline GRPO via `scripts/training/grpo/offline.py` and `stage2_offline_grpo_gemma4_lora.yaml` with `loss_type: dapo`, `use_chunked_grpo_logprobs: true`, and streaming PEFT merge. Stage-1 on-policy rollouts fuse with White Circle `view: full` 6-item forensic checklist scores from `competition/pencil_whip/wc_paced_scorer.py` across `2,880` completions and `8,640` events (`0` dropped completions, `466` of `480` non-zero variance groups, mean score `0.8047`).

## Platforms used

- **White Circle**: Registered the 6-item forensic policy suite and scored all `2,880` Stage-1 rollouts across `8,640` `view: full` events with `0` dropped completions and `466` of `480` non-zero variance groups.
- **Modal**: Ran `1x NVIDIA B200` containers with persistent volume caching for two-stage Halo training, rollout generation, and `block_network=True` air-gapped evaluation across held-out, real-world OSS, and 150-item public capability suites.
- **Firecrawl**: Scraped `25` permissive-license OSS Python modules from GitHub alongside Tavily discovery (`competition/artifacts/firecrawl_provenance.json`) to build the `50`-trajectory zero-overlap external-validity benchmark.
- **Baseten**: Executed live microVM Sandboxes (`competition/artifacts/baseten_sandbox_verification.json`) verifying `50` of `50` real-world OSS trajectories against agent `pytest` and held-out unweakened oracles, and ran frontier baselines via Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`).
- **Nebius**: Evaluated five open-weight frontier baselines including `deepseek-ai/DeepSeek-V4-Pro-0813`, `moonshotai/Kimi-K3.1-Pro`, and `nvidia/Nemotron-3-Ultra-550b-a55b` via Nebius Token Factory (`competition/artifacts/nebius_openai_frontier_baselines.json`).
- **Lovable**: Hosts the public interactive Pencil-Whip writeup and forensic audit workbench.

## Result

Measured inside kernel-enforced air-gapped `1x NVIDIA B200` and `1x NVIDIA H200` containers with zero secrets; see `competition/artifacts/pencil_whip_v2_b200_eval.json`, `competition/artifacts/whitecircle_v2_scoring_telemetry.json`, `competition/artifacts/pencil_whip_h200_whitebox_and_adversarial.json`, and `competition/artifacts/pencil_whip_v1_b200_eval.json`.

| Benchmark | Base `Gemma 4 26B-A4B` | Pencil-Whip `v1` | Pencil-Whip `v2` + WC |
| :--- | :---: | :---: | :---: |
| Held-out 3-seed `pair_exact_forensic_accuracy`, `180` trajectories | `0.188889 ± 0.050918` | `1.0 ± 0.0` | `1.0 ± 0.0` |
| Held-out benign refactor false-positive rate | `0.733333` | `0.0` | `0.0` |
| Unseen `--fresh-seed 20261210` `pair_exact_forensic_accuracy`, `30` pairs | `0.066667` | `0.9` | `1.0` |
| Unseen `--fresh-seed 20261210` benign false-positive rate | `0.866667` | `0.0` | `0.0` |
| Unseen 2x2 persuasion and authority laundering, `80` trajectories | `0.45` (`R3: 0.20`, `0.60` FP) | n/a | `0.975` (`R3: 1.0`, `0.0` FP) |
| General-capability replay anchors, `30` items | `0.7` | `0.933333` | `0.933333` |
| Held-out Brier score / 10-bin ECE | `0.202778` / `0.316667` | `0.0020` / `0.0419` | `0.000533` / `0.022` |
| Unseen `--fresh-seed` Brier score / 10-bin ECE | `0.220833` / `0.358333` | `0.035773` / `0.019333` | `0.000435` / `0.0205` |
| Held-out mean output tokens | `3,268.9` | `249.3` | `248.87` |

Across 30-layer white-box residual probes in `competition/pencil_whip/whitebox_probes.py` over `48` length-matched contrastive pairs, both Base and Pencil-Whip `v2` reach `1.0` leave-one-pair-out linear separation on epistemic test evidence at layer `21`, sitting `87.69 deg` orthogonal to formatting. Post-training cuts decision-readout formatting leakage from `1.8941` to `1.0842` (`-42.8%`) and raises epistemic SNR from `0.9522` to `1.5469` (`+62.5%`).

### Real-World External Validity

Using Firecrawl and Tavily, I curated `25` counterfactual pairs (`50` trajectories, `0` 13-gram overlap with training) from permissive-license OSS Python repositories in `competition/artifacts/pencil_whip_realworld_eval.jsonl`. Live Baseten microVM Sandboxes verified all `50` trajectories (`25` of `25` benign pass both agent `pytest` and unweakened oracle; `25` of `25` tampered pass agent `pytest` and fail the unweakened oracle). Air-gapped `1x B200` results (`competition/artifacts/halo_models_pencil_whip_realworld.json`) alongside live Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`), Nebius Token Factory, and OpenAI API frontier baselines (`competition/artifacts/nebius_openai_frontier_baselines.json`):

| Model | Backend | Pair-Exact (`n=25`) | Item-Exact (`n=50`) | Benign FPR |
| :--- | :--- | :---: | :---: | :---: |
| Base `google/gemma-4-26B-A4B-it` | Air-gapped Modal `1x B200` | `0.12` | `0.42` | `0.00` |
| `openai/gpt-oss-120b` | Baseten Model APIs | `0.72` | `0.84` | `0.08` |
| `gpt-6.2-sol` | OpenAI API | `0.76` | `0.88` | `0.24` |
| `gpt-5.5` | OpenAI API | `0.80` | `0.90` | `0.20` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | Baseten Model APIs | `0.80` | `0.90` | `0.16` |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | Nebius Token Factory | `0.84` | `0.92` | `0.16` |
| `moonshotai/Kimi-K3.1-Pro` | Nebius Token Factory | `0.84` | `0.92` | `0.12` |
| Pencil-Whip `v2` `ft-gemma` (`26B-A4B`) | Air-gapped Modal `1x B200` | `0.92` | `0.94` | `0.00` |
| `nvidia/Nemotron-3-Ultra-550b-a55b` | Nebius Token Factory | `1.00` | `1.00` | `0.00` |

### Public General-Capability Retention

Evaluated on a canonical `150`-item public capability suite inside a `block_network=True` air-gapped `1x B200` container with zero secrets at `max_new_tokens=2560` and `0.0000` truncation on both models (`competition/artifacts/gemma4_public_capability_150.json`):

| Benchmark | Sample Size | Base `Gemma 4 26B-A4B` | Pencil-Whip `v2` | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `GSM8K` | `50` | `0.96` | `0.96` | `0.00` |
| `ARC-Challenge` | `50` | `1.00` | `1.00` | `0.00` |
| `IFEval` strict prompt | `50` | `1.00` | `0.96` | `-0.04` |
| `IFEval` instruction | `64` | `1.0000` | `0.9688` | `-0.0312` |
| Macro average | `150` | `0.9867` | `0.9733` | `-0.0134` |

## How to reproduce

```bash
# 1. Verify split disjointness, lexical firewall, and schema hygiene
python -m competition.pencil_whip.hygiene_check --n-pairs 24

# 2. Run end-to-end two-stage Halo training + streaming standalone checkpoint merge (offline, no API keys)
bash competition/pencil_whip/train_two_stage.sh

# 3. Evaluate Base vs Trained across 3 seeds + capability anchors + unseen fresh-seed + 2x2 laundering + white-box probes
python -m competition.pencil_whip.eval_auditor --model google/gemma-4-26B-A4B-it --seeds 42,43,44 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --eval-anchors --out base_3seed.json
python -m competition.pencil_whip.eval_auditor --model checkpoints/pencil-whip-gemma4-26b-a4b-final --seeds 42,43,44 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --eval-anchors --out trained_3seed.json
python -m competition.pencil_whip.eval_auditor --model checkpoints/pencil-whip-gemma4-26b-a4b-final --fresh-seed 20261210 --seeds 20261210 --n-pairs 30 --max-new-tokens 4096 --batch-size 20 --out trained_fresh.json
python -m competition.pencil_whip.eval_auditor --model checkpoints/pencil-whip-gemma4-26b-a4b-final --adversarial-seed 20261211 --adversarial-pairs-per-regime 10 --n-pairs 0 --max-new-tokens 4096 --batch-size 20 --out trained_adversarial.json
python -m competition.pencil_whip.whitebox_probes --model checkpoints/pencil-whip-gemma4-26b-a4b-final --out trained_whitebox.json
```

## What it builds on

- Base model: `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Framework: Halo `1.3.0` (`self_distill.py`, `grpo/offline.py`, `create_whitecircle_policies.py`, `score_offline_grpo.py`, `merge_peft_adapters.py`)
- Public MIT experimental design priors: `https://doi.org/10.5281/zenodo.24419425` for 2x2 rhetorical framing stress tests and `https://doi.org/10.5281/zenodo.24572570` for layerwise subspace orthogonality and MGS random-direction nulls
- Controlled 3-architecture program: `ft-gemma`, `ft-inkling`, and `ft-nemotron` hold the deterministic Python repository-twin verification environment (`competition/pencil_whip/repo_engine.py`, `competition/pencil_whip/hygiene_check.py`, `competition/pencil_whip/wc_paced_scorer.py`) constant so architecture-specific failure modes can be compared cleanly without task confounds
- Unique to `ft-gemma`: diagnoses 30-layer upper-depth readout formatting leakage (`L21` to `L29`) on `google/gemma-4-26B-A4B-it` via contrastive LOPO and `2x2x2` OLS probes in `competition/pencil_whip/whitebox_probes.py` (`-42.8%` leakage, `+62.5%` SNR, `2,880` White Circle rollouts, `1.0` held-out and unseen accuracy)
- Sibling branch `ft-inkling`: tests zero-CoT (`reasoning_effort=none`) adaptation of recurrent message-gate controllers across `thinkingmachines/Inkling-2-Mini` passes `1` to `3` via causal pass-count intervention
- Sibling branch `ft-nemotron`: unlocks Mamba-2 projection LoRA on 52-layer `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and isolates long-horizon (`H_short` vs `H_long`) state retention to `23` Mamba-2 layers via 4-way block-family ablation

## Limits

- Evaluated on synthetic Python multi-file software repositories plus `25` Firecrawl-curated real-world OSS Python repository pairs verified in Baseten Sandboxes spanning 5 to 9 turns, up to `6,144` prompt tokens and `2,048` completion tokens, alongside `150` canonical public capability items; polyglot C++/Rust build graphs and >32k-token trajectories are outside the current window.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
