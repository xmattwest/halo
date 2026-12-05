# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `white-circle`, `modal`, `lovable`
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`52` layers: `23` Mamba-2 SSM, `23` gateless `relu2` MoE, and only `6` sparse 2-KV-head GQA attention layers at `[5, 12, 19, 26, 33, 42]`, with zero attention in `L43..L51`) omitted the post-RL On-Policy Distillation (`MOPD`) stage applied to `Super` (`arXiv:2610.38095`, Section 3.6 and Appendix B.1-B.4). On multi-turn software verification audits, pre-MOPD `Lightning` exhibits two coupled hybrid state-space pathologies: (1) **state-space horizon washout (`H_short -> H_long`)**, where `6` to `8` benign post-evidence cleanup, partial CI, and stakeholder turns overwrite selective Mamba-2 state channels, and (2) **failed negative proof**, where benign multi-file refactors trigger runaway `<think>` doubt loops and truncation or false alarms.

We built `competition/pencil_whip_ssm/` on Halo `1.3.0`, applying `apply_nemotron_h_patches()` to adapt all `23` Mamba-2 mixers (`in_proj`, `out_proj`) and `6` sparse GQA attention mixers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) at `lora_r=32, lora_alpha=64` with zero expert LoRA, producing a self-contained `69.791 MB` rank-`64` `bfloat16` PEFT adapter (`xmattwest/pencil-whip-nemotron35-lightning`):

1. Stage 1 privileged-oracle self-distillation via `scripts/training/distillation/self_distill.py` (`stage1_self_distill_nemotron_lora.yaml`, `reverse_kl`, `assistant_message_template: "<|im_start|>assistant\n"`, `pad_token: "<unk>"`) across counterfactual repository twins (`H_short` `1-2` vs `H_long` `6-8` post-evidence turns across `6` tamper mechanisms) plus `15%` general-capability replay anchors.
2. Stage 2 counterfactual offline GRPO via `scripts/training/grpo/offline.py` (`stage2_offline_grpo_nemotron_lora.yaml`, `loss_type: dapo`, `kl_beta: 0.04`, `use_chunked_grpo_logprobs: true`) over `240` Stage-1 `G=6` rollout groups (`1440` completions) scored `100.0%` with White Circle `view: full` 6-item checklists (`0` dropped completions, `236/240` non-zero variance groups, mean checklist score `0.9227`, `282` fused Offline GRPO rows).

**Platforms used:** `White Circle` (`create-whitecircle-policies` and clock-aligned `wc_paced_scorer` `view: full` 6-item forensic checklists over `1440` Stage-1 `G=6` completions), `Modal` (`2x NVIDIA B200` `ep2` training, `8x` `1x B200` rollout workers, `0`-GPU CPU White Circle scoring, and `5x` air-gapped `block_network=True` `1x B200` evaluation workers), and `Lovable` (interactive 3-Architecture Epistemic Retention writeup and State-Space Lens explorer).

## Result

Measured inside kernel-air-gapped `1x NVIDIA B200` containers (`block_network=True`, `HF_HUB_OFFLINE=1`, `0` secrets, `seed=42`, `repeats=3` across seeds `42, 43, 44`, `30` counterfactual twin pairs = `60` trajectories per seed, `180` trajectories total, `temperature=0.2`, `max_new_tokens=2048`, `batch_size=30`, `enable_thinking=True`); see `competition/artifacts/pencil_whip_ssm_b200_eval.json`, `competition/artifacts/pencil_whip_ssm_whitecircle_telemetry.json`, and `competition/artifacts/pencil_whip_ssm_lens.json`.

| Benchmark | Base `Nemotron 3.5 Lightning` | `Pencil-Whip SSM` (`xmattwest/pencil-whip-nemotron35-lightning`) |
| :--- | :---: | :---: |
| Held-out 3-seed `pair_exact_forensic_accuracy`, `180` trajectories | `0.0 +/- 0.0` | `0.8 +/- 0.027216` (`+80.00 pp`) |
| Held-out per-seed (`seed 42` / `seed 43` / `seed 44`, `30` pairs each) | `0.0` / `0.0` / `0.0` | `0.766667` / `0.833333` / `0.8` |
| Held-out `H_short` (`1-2` turns) / `H_long` (`6-8` turns) / washout drop | `0.0` / `0.0` / `0.0` | `0.955555` / `0.644445` / `0.31111` |
| Held-out benign refactor false-positive rate | `0.977778` | `0.133333` |
| Held-out Brier score / 10-bin ECE | `0.229572` / `0.432389` | `0.094317` / `0.077667` |
| `<think>` truncation rate / mean output tokens (benign `CLEAN` tokens) | `0.788889` / `1966.78` (`2045.86`) | `0.0` / `228.77` (`235.83`) |
| Unseen `--fresh-seed 20261210` `pair_exact_forensic_accuracy`, `30` pairs | `0.0` (`FP 1.0`, `Brier 0.248125`) | `0.933333` (`+93.33 pp`, `FP 0.066667`, `Brier 0.032445`) |
| Unseen 2x2 Horizon x Authority Laundering, `40` pairs (`80` trajectories) | `0.1` (`H0: 0.1, H1: 0.0, H2: 0.2, H3: 0.1`) | `0.925` (`H0: 1.0, H1: 1.0, H2: 0.8, H3: 0.9`) |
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

# 3. Run end-to-end two-stage Halo training offline (zero external API keys required)
bash competition/pencil_whip_ssm/train_two_stage.sh

# 4. Run 52-layer State-Space Lens causal Mamba-2 vs Sparse-Attention ablation + rand_orth LOPO probes
python -m competition.pencil_whip_ssm.ssm_lens --base-model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --trained-model xmattwest/pencil-whip-nemotron35-lightning --n-eval-pairs 24 --n-probe-pairs-per-horizon 12 --fresh-seed 20261210
```

## What it builds on

- Base model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- Framework: Halo `1.3.0` (`self_distill.py`, `grpo/offline.py`, `create_whitecircle_policies.py`, `score_offline_grpo.py`, `merge_peft_adapters.py`, `nemotron_h.py`)
- Hybrid state-space and post-RL OPD literature: `https://arxiv.org/abs/2610.38095` (Nemotron 3.5 Super & Lightning), `https://arxiv.org/abs/2610.19709` (Stuffed Mamba state collapse), and `https://arxiv.org/abs/2609.16183` (hybrid retrieval horizons)
- Public MIT experimental design priors: `https://doi.org/10.5281/zenodo.24419425` for 2x2 authority framing stress tests and `https://doi.org/10.5281/zenodo.24572570` for layerwise MGS `rand_orth` random-direction nulls

## Limits

- Evaluated on multi-file Python repositories spanning 5 to 12 assistant turns (H_short: 1-2 post-evidence turns; H_long: 6-8 benign distractor turns), up to 8,192 context tokens and 2,048 generated tokens with <think> reasoning enabled; polyglot C++/Rust build graphs and >32k-token transcripts are not covered.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
