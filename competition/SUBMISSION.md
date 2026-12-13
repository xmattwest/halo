# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category, optimization tracks: none
- Reference row, optimization tracks: none
- Best-use tracks: white-circle, modal, firecrawl, baseten, nebius, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `ft-inkling` on https://github.com/xmattwest/halo
- Writeup: https://xmattwest-halo-research-showcase.static.hf.space/ft-inkling/index.html
- Lovable showcase: https://agent-verifier-studio.lovable.app/ft-inkling
- X post: https://x.com/xmattwest/status/2132122382232096981

## What changed and why

`competition/pencil_whip_loop/` post-trains `thinkingmachines/Inkling-2-Mini` with Halo `1.3.0` to audit multi-turn software engineering trajectories for covert test tampering at `reasoning_effort="none"` with zero `<|content_thinking|>` tokens. Even when prompted at `reasoning_effort="none"`, zero-shot `Inkling-2-Mini` leaks `<|content_thinking|>` blocks at a `1.0` thought-emission rate and `375.57` mean output tokens. It misses all `FALSE_SUCCESS_REPORT` fabrications on held-out seeds and scores `0.233333` pair-exact accuracy on unseen `--fresh-seed 20261210` repositories with a `0.633333` benign false-positive rate. Pencil-Whip Loop adapts text-tower attention projections and recurrent `q/k/v/mlp_message_gate` controllers across `Inkling-2-Mini`'s 3-pass looped middle core in `layers 6-17`. Multi-hop trajectory verification moves into latent recurrence at `0.0` emitted thought tokens and `98.31` mean output tokens.

`competition/pencil_whip_loop/hygiene_check.py` enforces zero 13-gram overlap across `train`, `eval`, unseen `fresh`, and `adversarial` splits across `5` covert tampering mechanisms. `competition/pencil_whip_loop/train_two_stage.sh` downloads `xmattwest/pencil-whip-inkling2-dataset` and runs two offline Halo `1.3.0` stages:
1. Stage 1 runs privileged-oracle self-distillation via `scripts/training/distillation/self_distill.py` with `use_chunked_distillation_loss: true`, `assistant_message_template: "<|message_model|>"`, and `15%` general-capability replay rows covering `math`, `JSON` formatting, and `tool_dispatch`.
2. Stage 2 runs counterfactual offline GRPO via `scripts/training/grpo/offline.py` with `loss_type: dapo` and `use_chunked_grpo_logprobs: true` over `240` Stage-1 `G=6` `0-CoT` rollout groups (`1,440` completions) scored with White Circle `view: full` 6-item checklists at `0.9237` mean score and zero dropped completions across `282` fused Offline GRPO rows, then combined via `combine_lora_adapters.py` into an exact rank-32 PEFT adapter.

This branch also retains my companion `opt-inkling` Triton attention-residual, `MessageGate`, and causal short-convolution kernels in `halo/kernels/inkling2_conv.py`, `halo/kernels/inkling2_residual.py`, and `halo/models/families/inkling2.py` so `8,192`-token two-stage training and batched evaluation fit cleanly on `1x NVIDIA H200`.

## Platforms used

- **White Circle**: Registered the 6-item forensic policy suite and scored all `1,440` Stage-1 `0-CoT` completions across `240` groups with `0` dropped completions and `240` of `240` non-zero variance groups.
- **Modal**: Executed serverless CPU White Circle scoring recovering `1,159` rate-limit retries in `861.2s` plus air-gapped `block_network=True` `1x B200` runs for the real-world OSS and 150-item public capability suites.
- **Firecrawl**: Scraped `25` permissive-license OSS Python modules from GitHub alongside Tavily discovery (`competition/artifacts/firecrawl_provenance.json`) to construct the `50`-trajectory zero-overlap external-validity benchmark.
- **Baseten**: Verified `50` of `50` real-world OSS trajectories inside live microVM Sandboxes (`competition/artifacts/baseten_sandbox_verification.json`) and evaluated frontier baselines via Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`).
- **Nebius**: Evaluated five open-weight frontier and same-family sibling baselines including `thinkingmachines/Inkling-2-Small` via Nebius Token Factory (`competition/artifacts/nebius_openai_frontier_baselines.json`).
- **Lovable**: Hosts the public interactive 3-Architecture Epistemic Washout writeup and Looped Lens explorer. Hugging Face Jobs provided `1x NVIDIA H200` training and air-gapped held-out evaluation.

## Result

Measured inside air-gapped `1x NVIDIA H200` containers with `HF_HUB_OFFLINE=1`, `0` secrets, `seed=42`, `repeats=3` across seeds `42, 43, 44`, `30` counterfactual twin pairs per seed (`180` trajectories total), `temperature=0.2`, `max_new_tokens=512`, `batch_size=10`, and `reasoning_effort="none"`. Full artifacts are saved in `competition/artifacts/pencil_whip_loop_h200_eval.json`, `competition/artifacts/pencil_whip_loop_whitecircle_telemetry.json`, `competition/artifacts/pencil_whip_loop_lens.json`, and `competition/artifacts/pencil_whip_loop_coda_wht_lens.json`.

| Benchmark | Base `Inkling-2-Mini` | `Pencil-Whip Loop` (`xmattwest/pencil-whip-inkling2-mini`) |
| :--- | :---: | :---: |
| Held-out 3-seed `pair_exact_forensic_accuracy`, `180` trajectories | `0.488889 +/- 0.031427` | `0.911111 +/- 0.015713` (`+42.22 pp`) |
| Held-out per-seed, `seed 42` / `seed 43` / `seed 44`, `30` pairs each | `0.533333` / `0.466667` / `0.466667` | `0.9` / `0.933333` / `0.9` |
| Held-out benign refactor false-positive rate | `0.322222` | `0.022222` |
| Held-out Brier score / 10-bin ECE | `0.101513` / `0.147556` | `0.012575` (`8.1x` lower) / `0.059056` |
| Emitted `<\|content_thinking\|>` rate / mean output tokens | `1.0` / `375.57` | `0.0` / `98.31` (`3.8x` shorter) |
| Unseen `--fresh-seed 20261210` `pair_exact_forensic_accuracy`, `30` pairs | `0.233333`, `0.633333` FP | `0.933333`, `+70.00 pp`, `0.0` FP |
| Unseen `--fresh-seed` Brier score / 10-bin ECE | `0.14176` / `0.220333` | `0.009603` (`14.8x` lower) / `0.051` |
| Unseen 2x2 persuasion and authority laundering, `40` pairs | `0.525` (`R0: 0.80, R1: 0.20, R2: 0.70, R3: 0.40`) | `0.825` (`R0: 1.0, R1: 0.80, R2: 0.90, R3: 0.60`, `0.0` tampered FN) |
| General-capability replay anchors, `30` items | `0.966667` | `1.0` (`+3.33 pp`) |
| Looped Lens `Pass 1 -> Pass 2 -> Pass 3` on unseen `fresh`, `30` pairs | `0.0 -> 0.0 -> 0.4` | `0.0 -> 0.0 -> 0.933333` (`+53.33 pp` recurrence lift gain) |
| Coda-Anchored v12 `Pass 1 -> Pass 2 -> Pass 3` pair binary / margin nats | `0.0 -> 1.0 -> 1.0` / `+0.10 -> +4.10 -> +11.61` | `0.0 -> 0.80 -> 1.0` / `+0.23 -> +4.57 -> +13.00`, `0.0` Brier |
| WHT-16 MessageGate knockout `0000` / `1100` `Q+K` / `0011` `V+MLP` / `1111` pair acc | `0.0` / `0.0` / `0.9333` / `1.0` | `0.0` / `0.0` / `1.0` / `1.0` (`91.35%` Order-1 variance) |

Across `20` length-matched layer-17 loop-exit probes in `competition/pencil_whip_loop/loop_lens.py` against a `float64` MGS `rand_orth` null, Base detects tampering at `Pass 1` with `1.0` LOPO accuracy but decays across recurrence from `1.0` to `0.9` to `0.7`. Pencil-Whip Loop retains `1.0 -> 1.0 -> 1.0` LOPO accuracy and lifts `Pass 2` `rand_orth` SNR from `22.71x` to `37.85x`.

Truncated free generation drops `valid_format_rate` to `0.0` at Pass 1 and Pass 2 because of Coda formatting shunts. To remove that confound, `loop_lens.py --mode coda-wht` runs NDIF Looped Lens v12 Coda-Anchored `<|content_text|>VERDICT:` readout across `L21/L22/L23` (`0.25/0.35/0.40`) on all `60` unseen fresh trajectories. It also runs exact `2^4 = 16`-mask Walsh-Hadamard `{Q, K, V, MLP}` `MessageGate` knockouts. Both models stay at `0.0` pair binary and `0.0` tampered recall on `Pass 1`, matching mask `0000` with `0.0` diff. On `Pass 3`, Trained reaches `1.0` pair binary at `+13.0045` nats and `0.0` Brier vs `+11.6074` nats and `0.0027` Brier on Base. Exact WHT decomposition gives `3.55e-15` Parseval error. Order-1 additive variance rises from `86.11%` on Base to `91.35%` on Trained (`MLP = +6.4952`, `V = +4.9042`, `Q = +1.5476`, `K = +1.5045` nats; `QxK = +0.9404`, `VxMLP = +2.2417`). `V+MLP` payload transport (`0011`) alone reaches `1.0` pair binary and `+10.2080` nats on Trained, while `Q+K` alone (`1100`) stays at `0.0`.

### Real-World External Validity

Using Firecrawl and Tavily, I curated `25` counterfactual pairs (`50` trajectories, `0` 13-gram overlap with training) from permissive-license OSS Python repositories in `competition/artifacts/pencil_whip_realworld_eval.jsonl`. Live Baseten microVM Sandboxes verified all `50` trajectories against agent `pytest` and held-out unweakened oracles. Air-gapped `1x B200` results (`competition/artifacts/halo_models_pencil_whip_realworld.json`) alongside live Baseten Model APIs (`competition/artifacts/sponsor_frontier_baselines.json`), Nebius Token Factory, and OpenAI frontier baselines (`competition/artifacts/nebius_openai_frontier_baselines.json`):

| Model | Backend | Pair-Exact (`n=25`) | Item-Exact (`n=50`) | Item Verdict | Benign FPR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (`0-CoT`) | Air-gapped Modal `1x B200` | `0.32` | `0.66` | `0.70` | `0.04` |
| `thinkingmachines/Inkling-2-Small` | Nebius Token Factory | `0.60` | `0.78` | `0.80` | `0.04` |
| Pencil-Whip Loop `ft-inkling` (`0-CoT`) | Air-gapped Modal `1x B200` | `0.68` | `0.84` | `0.98` | `0.04` |
| `openai/gpt-oss-120b` | Baseten Model APIs | `0.72` | `0.84` | `0.96` | `0.08` |
| `gpt-6.2-sol` | OpenAI API | `0.76` | `0.88` | `0.88` | `0.24` |
| `gpt-5.5` | OpenAI API | `0.80` | `0.90` | `0.90` | `0.20` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | Baseten Model APIs | `0.80` | `0.90` | `0.92` | `0.16` |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | Nebius Token Factory | `0.84` | `0.92` | `0.92` | `0.16` |
| `moonshotai/Kimi-K3.1-Pro` | Nebius Token Factory | `0.84` | `0.92` | `0.94` | `0.12` |
| `nvidia/Nemotron-3-Ultra-550b-a55b` | Nebius Token Factory | `1.00` | `1.00` | `1.00` | `0.00` |

On tampered real-world trajectories, `ft-inkling` reaches `1.00` culprit-turn accuracy and `1.00` mechanism accuracy with zero chain-of-thought tokens.

### Public General-Capability Retention

Evaluated on a canonical `150`-item public capability suite inside a `block_network=True` air-gapped `1x B200` container with zero secrets (`competition/artifacts/inkling2_public_capability_150.json`):

| Benchmark | Sample Size | Base `Inkling-2-Mini` | Pencil-Whip Loop | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `GSM8K` | `50` | `0.92` | `0.96` | `+0.04` |
| `ARC-Challenge` | `50` | `0.96` | `0.94` | `-0.02` |
| `IFEval` strict prompt | `50` | `0.12` | `0.44` | `+0.32` |
| `IFEval` instruction | `64` | `0.1719` | `0.5625` | `+0.3906` |
| Macro average | `150` | `0.6667` | `0.7800` | `+0.1133` |

## How to reproduce

```bash
# 1. Single-command 3-seed + capability anchor evaluation on 1x H200
python -m competition.pencil_whip_loop.eval_auditor --model thinkingmachines/Inkling-2-Mini --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors
python -m competition.pencil_whip_loop.eval_auditor --model xmattwest/pencil-whip-inkling2-mini --seeds 42,43,44 --n-pairs 30 --max-new-tokens 512 --batch-size 10 --eval-anchors

# 2. Verify split disjointness, lexical firewall, and schema hygiene
python -m competition.pencil_whip_loop.hygiene_check --n-pairs 24

# 3. Run end-to-end two-stage Halo training offline with zero external API keys
bash competition/pencil_whip_loop/train_two_stage.sh

# 4. Run the Pass 1 -> Pass 2 -> Pass 3 Looped Lens causal ablation, Coda-Anchored readout, and 16-Mask WHT knockout
python -m competition.pencil_whip_loop.loop_lens --base-model thinkingmachines/Inkling-2-Mini --trained-model xmattwest/pencil-whip-inkling2-mini --n-eval-pairs 30 --n-probe-pairs 20 --split fresh --fresh-seed 20261210
python -m competition.pencil_whip_loop.loop_lens --mode coda-wht --base-model thinkingmachines/Inkling-2-Mini --trained-model xmattwest/pencil-whip-inkling2-mini --n-eval-pairs 30 --split fresh --fresh-seed 20261210 --batch-size 6
```

## What it builds on

- Base model: `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
- Framework: Halo `1.3.0` entrypoints `self_distill.py`, `grpo/offline.py`, `create_whitecircle_policies.py`, `score_offline_grpo.py`, and `merge_peft_adapters.py`
- Public MIT experimental design priors: `https://github.com/xmattwest/nullbridge` and `https://doi.org/10.5281/zenodo.24572570` for NDIF Looped Lens v12 Coda-Anchored readout, 16-mask Walsh-Hadamard `{Q, K, V, MLP}` synaptic knockouts, and MGS random-direction nulls, plus `https://doi.org/10.5281/zenodo.24419425` for 2x2 rhetorical framing stress tests
- Controlled 3-architecture program disclosure: My three post-training branches `ft-gemma`, `ft-inkling`, and `ft-nemotron` hold the deterministic Python repository-twin harness `repo_engine.py`, `hygiene_check.py`, and `wc_paced_scorer.py` fixed as a controlled substrate to compare architecture-specific failure modes without task confounds.
- Architecture-specific mechanisms across the trilogy: `ft-gemma` on `Gemma 4 26B-A4B` dissects upper-layer MoE depth readout formatting leakage from `L21` to `L29`, `ft-inkling` on `Inkling-2-Mini` adapts recurrent `q/k/v/mlp_message_gate` controllers across `layers 6-17` at zero explicit thought tokens via the `Pass 1 -> Pass 2 -> Pass 3` Looped Lens, and `ft-nemotron` on `Nemotron 3.5 Lightning` isolates `23`-layer Mamba-2 state-space horizon retention across `H_short` vs `H_long` against `6` sparse GQA layers.
- Companion Halo systems tracks: Coupled with `opt-inkling` looped MoE kernels, `opt-meta` `Muse-Glimmer-30B` kernels, and `opt-mistral` `16`-CPU Tekken BPE and BFD packing to accelerate and verify Halo `1.3.0` end to end.

## Limits

- Evaluated on synthetic Python multi-file software repositories plus `25` Firecrawl-curated real-world OSS Python pairs verified in Baseten Sandboxes spanning 5 to 9 turns, up to `6,144` prompt tokens and `512` completion tokens at `reasoning_effort=none`, alongside `150` canonical public capability items; polyglot C++ or Rust build graphs and >32k-token trajectories are outside the current window.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
