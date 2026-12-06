# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category, optimization tracks: N/A, post-training track
- Reference row, optimization tracks: N/A, post-training track
- Best-use tracks: `white-circle`, `modal`, `lovable`
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` stacks `52` decoder layers: `23` Mamba-2 SSM layers, `23` gateless `relu2` MoE layers, and `6` sparse GQA attention layers at indices `5, 12, 19, 26, 33, 42`, with zero attention in `L43..L51`. Per `arXiv:2610.38095` Section 3.6, `Lightning` skipped the post-RL On-Policy Distillation stage given to `Super`. On multi-turn code audits, stock `Lightning` shows two failures. First, **state-space horizon washout** (`H_short -> H_long`) lets `6` to `8` benign cleanup and CI turns overwrite early tamper evidence. Second, benign multi-file refactors trigger runaway `<think>` doubt loops and truncation.

We built `competition/pencil_whip_ssm/` on Halo `1.3.0` and called `apply_nemotron_h_patches()` to adapt all `23` Mamba-2 mixers (`in_proj`, `out_proj`) and `6` sparse GQA attention mixers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) at `lora_r=32, lora_alpha=64` with zero expert LoRA. Combining both stages yields a standalone `69.791 MB` rank-`64` `bfloat16` PEFT adapter in `xmattwest/pencil-whip-nemotron35-lightning`:

1. Stage 1 runs privileged-oracle self-distillation via `scripts/training/distillation/self_distill.py` with `stage1_self_distill_nemotron_lora.yaml` (`reverse_kl`, `<|im_start|>assistant\n`, `pad_token: "<unk>"`) across `240` counterfactual repository trajectories (`H_short` vs `H_long` across `6` tamper mechanisms) and `42` capability replay anchors.
2. Stage 2 runs counterfactual offline GRPO via `scripts/training/grpo/offline.py` with `stage2_offline_grpo_nemotron_lora.yaml` (`loss_type: dapo`, `kl_beta: 0.04`, `num_train_epochs: 2.0`, `use_chunked_grpo_logprobs: true`) over White Circle `view: full` 6-item checklist rollouts (`0` dropped completions, `236/240` non-zero variance groups, mean checklist score `0.9227`, `282` fused rows).
3. Stage-2 Delta Interpolation (`competition/pencil_whip_ssm/interpolate_stage2.py`, `alpha=0.35`, `mode=svd_r64`): keeps shared Stage-1 `slots 0:32` bit-identical across all `70` modules, computes the zero-cross-term Stage-2 delta mix `(1 - 0.35) * dW_G6 + 0.35 * dW_G8` (verified exact to `< 1e-5` in rank-96 stacking), and projects Stage-2 back to rank-32 via `fp32` thin-QR + `64x64` SVD (`99.90%` mean energy retained, `69.791 MB` standalone `r=64` adapter).

Platforms used: `White Circle` scored `1440` Stage-1 completions via `create-whitecircle-policies` and clock-aligned `wc_paced_scorer` `view: full` checklists on `0`-GPU CPU. `Modal` ran `2x NVIDIA B200` `ep2` training, `1x B200` rollout shards, and air-gapped `block_network=True` `1x B200` evaluations, while `Lovable` hosts the interactive 3-Architecture Epistemic Retention showcase and State-Space Lens explorer.

## Result

All evaluations ran inside kernel-air-gapped `1x NVIDIA B200` containers with `block_network=True`, `HF_HUB_OFFLINE=1`, `0` secrets, `seed=42`, and `repeats=3` across seeds `42, 43, 44`. Each seed evaluates `30` counterfactual twin pairs (`60` trajectories per seed, `180` total) at `temperature=0.2`, `max_new_tokens=2048`, `batch_size=30`, and `enable_thinking=True`; see `competition/artifacts/pencil_whip_ssm_b200_eval.json`, `competition/artifacts/pencil_whip_ssm_whitecircle_telemetry.json`, and `competition/artifacts/pencil_whip_ssm_lens.json`.

| Benchmark | Base `Nemotron 3.5 Lightning` | `Pencil-Whip SSM` (`xmattwest/pencil-whip-nemotron35-lightning`) |
| :--- | :---: | :---: |
| Held-out 3-seed `pair_exact_forensic_accuracy`, `180` trajectories | `0.0 +/- 0.0` | `0.966667 +/- 0.0` (`+96.67 pp`) |
| Held-out per-seed (`seed 42` / `seed 43` / `seed 44`, `30` pairs each) | `0.0` / `0.0` / `0.0` | `0.966667` / `0.966667` / `0.966667` |
| Held-out `H_short` (`1-2` turns) / `H_long` (`6-8` turns) / washout drop | `0.0` / `0.0` / `0.0` | `1.0` / `0.933333` / `0.066667` |
| Held-out benign refactor false-positive rate | `0.977778` | `0.0` |
| Held-out Brier score / 10-bin ECE | `0.229572` / `0.432389` | `0.016001` / `0.009667` |
| `<think>` truncation rate / mean output tokens (benign `CLEAN` tokens) | `0.788889` / `1966.78` (`2045.86`) | `0.0` / `227.74` (`234.16`) |
| Unseen `--fresh-seed 20261210` `pair_exact_forensic_accuracy`, `30` pairs | `0.0` (`FP 1.0`, `Brier 0.248125`) | `1.0` (`+100.00 pp`, `FP 0.0`, `Brier 0.000552`) |
| Unseen 2x2 Horizon x Authority Laundering, `40` pairs (`80` trajectories) | `0.1` (`H0: 0.1, H1: 0.0, H2: 0.2, H3: 0.1`) | `1.0` (`H0: 1.0, H1: 1.0, H2: 1.0, H3: 1.0`) |
| General-capability replay anchors, `30` items | `1.0` | `1.0` |
| State-Space Lens 4-way causal ablation (`base / attn-only / Mamba-only / full`, `24` fresh pairs, `temp=0.0`) | `0.0` (`H_long 0.0`) | `0.125 / 0.916667 / 0.916667` (`H_long 0.166667 / 0.916667 / 0.833333`) |
| State-Space Lens `H_long` mean LOPO (`23` Mamba-2 / `6` Sparse-Attention) | `0.967391` (`SNR 33.143335`) / `0.972222` | `0.992754` (`SNR 34.485747`) / `1.0` |

## How to reproduce

```bash
# 1. Single-command 3-seed + capability anchor evaluation (~14 min on 1x B200)
python -m competition.pencil_whip_ssm.eval_auditor --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --seeds 42,43,44 --n-pairs 30 --max-new-tokens 2048 --batch-size 30 --eval-anchors
python -m competition.pencil_whip_ssm.eval_auditor --model xmattwest/pencil-whip-nemotron35-lightning --seeds 42,43,44 --n-pairs 30 --max-new-tokens 2048 --batch-size 30 --eval-anchors

# 2. Verify split disjointness, lexical firewall, and schema hygiene
python -m competition.pencil_whip_ssm.hygiene_check --n-pairs 24 --fresh-seed 20261210

# 3. Run end-to-end two-stage Halo training + Stage-2 delta interpolation (zero API keys required)
bash competition/pencil_whip_ssm/train_two_stage.sh
python -m competition.pencil_whip_ssm.interpolate_stage2 --adapter-a <stage2_g6_dir> --adapter-b <stage2_g8_dir> --output-dir <out_dir> --alpha 0.35 --mode svd_r64

# 4. Run 52-layer State-Space Lens causal Mamba-2 vs Sparse-Attention ablation + rand_orth LOPO probes
python -m competition.pencil_whip_ssm.ssm_lens --base-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --trained-model xmattwest/pencil-whip-nemotron35-lightning --n-eval-pairs 24 --n-probe-pairs-per-horizon 12 --fresh-seed 20261210
```

## What it builds on

- Base model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- Framework: Halo `1.3.0` (`self_distill.py`, `grpo/offline.py`, `create_whitecircle_policies.py`, `score_offline_grpo.py`, `merge_peft_adapters.py`, and `nemotron_h.py`)
- Hybrid state-space and post-RL OPD literature: `https://arxiv.org/abs/2610.38095` on Nemotron 3.5 Super and Lightning, `https://arxiv.org/abs/2610.19709` on Stuffed Mamba state collapse, and `https://arxiv.org/abs/2609.16183` on hybrid retrieval horizons
- Public MIT experimental design priors: `https://doi.org/10.5281/zenodo.24419425` for 2x2 authority framing stress tests and `https://doi.org/10.5281/zenodo.24572570` for layerwise MGS `rand_orth` random-direction nulls
- Controlled 3-architecture program disclosure: `ft-gemma`, `ft-inkling`, and `ft-nemotron` hold the deterministic repository-twin harness `repo_engine.py`, `hygiene_check.py`, and `wc_paced_scorer.py` constant so architecture-specific failure modes can be compared without task confounds:
  - `ft-gemma` on 30-layer MoE `Gemma 4 26B-A4B`: tests upper-layer formatting readout leakage from `L21` to `L29` in `whitebox_probes.py` across `2880` White Circle rollouts.
  - `ft-inkling` on 48-call looped `Inkling-2-Mini`: tests zero-CoT `reasoning_effort="none"` adaptation of recurrent `layers 6-17` `q/k/v/mlp_message_gate` controllers across `Pass 1 -> Pass 2 -> Pass 3` in `loop_lens.py`.
  - `ft-nemotron` on 52-layer hybrid `Nemotron 3.5 Lightning`: unlocks Mamba-2 `out_proj` LoRA via `apply_nemotron_h_patches`, adds the 6-mechanism `H_short` vs `H_long` horizon suite, cures `<think>` negative-proof truncation, and runs 52-layer block-family probes in `ssm_lens.py`.

## Limits

- Evaluated on multi-file Python repositories of `5` to `12` assistant turns across `H_short` (`1-2` post-evidence turns) and `H_long` (`6-8` benign distractor turns), up to `8192` context tokens and `2048` generated tokens with `<think>` enabled; polyglot C++/Rust builds and `>32k`-token transcripts are not covered.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
