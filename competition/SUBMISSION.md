# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

`Inkling-2-Mini` runs `48` decoder layer calls per forward because layers `6` through `17` repeat three times. Stock Halo `1.3.0` leaves its short causal convolutions, `B>=2` relative-bias FlexAttention loop, softcapped expert SwiGLU, block and loop-message attention residuals, loop message gates, and `200,058`-column softcapped LM head on unbatched or eager `fp32` paths. First, we added channel-last Triton `short_conv1d` and `dynamic_short_conv1d` in `halo/kernels/inkling2_conv.py` and batched `B>=2` relative-bias FlexAttention in `halo/models/attention/inkling2_relative_flex.py`, eliminating `[B, D, S]` transposes, `unfold` buffers, and row-by-row Python FlexAttention launches while keeping exact step-1 gradient-norm parity. Second, we added packed in-place Triton `GluCombine.softcapped_silu` in `halo/kernels/fused_glu.py` (`EPInkling2MoELayer`) plus fused Triton forward and backward kernels in `halo/kernels/inkling2_residual.py` for `BlockAttentionResidual`, `MessageAttentionResidual`, and packed `MessageGate` projections, removing `fp32` `[B, S, blocks+1, H]` HBM stream stacks. Third, we added supervised-token chunked softcap linear cross-entropy in `halo/models/families/inkling2.py` to skip masked prompt tokens and eliminate full-vocabulary `fp32` logit and `tanh` planes. All kernels pre-warm at model load and preserve exact micro-batch digests and loss trajectories.

## Result

We ran the full 12-point `inkling2-mini-sft-lora-1gpu` sweep on `1x NVIDIA H200` (`141 GB`) with `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f52`. The full `result.json` record is committed at `competition/artifacts/h200_r2_full_12pt_result.json` (improving over Round 1's `1.3471x` in `competition/artifacts/h200_full_12pt_result.json`).

- Geometric mean throughput across all `9` fitting points rises from `2,440.0` to `3,766.8 tokens/s/GPU` (`1.5438x`, `+54.38%`), with all `9` points outside noise and up to `2.065x` (`+106.5%`, `2,698.7` to `5,573.6 tokens/s/GPU`) at `seq 1k, batch 16` and `1.843x` (`+84.3%`, `2,863.8` to `5,276.7 tokens/s/GPU`) at `seq 2k, batch 8`.
- At `seq 32k, batch 1`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `105.4 GiB` and trains at `3,150.7 tokens/s/GPU`.
- Peak allocated memory drops by `52.2 GiB` (`136.6` to `84.4 GiB`, `-38.2%`) at `seq 4k, batch 5` and by `41.8 GiB` (`119.2` to `77.4 GiB`) at `1k x 16`, `2k x 8`, `8k x 2`, and `16k x 1`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, with `240/240` stepped parameters matching the first base repeat (`compare.py measure --point 8192x1` drops from `126.79s` to `97.61s` with identical `batch_digests_sha256`). On Blackwell `1x B200`, Round 1 reaches `1.488x` at `seq 8k, batch 1` (`5,650.6` vs `3,798.0 tokens/s/GPU`, `84.2` to `64.1 GiB`; see `competition/artifacts/b200_prelim_2pt_result.json`).

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,154.1 | 1,327.6 | `1.150x` | 53.6 | 51.0 | all 7 checks ok |
| `seq 1k, max=16` | 2,698.7 | 5,573.6 | `2.065x` | 119.2 | 77.4 | all 7 checks ok |
| `seq 2k, batch 1` | 2,217.4 | 2,596.7 | `1.171x` | 58.0 | 52.8 | all 7 checks ok |
| `seq 2k, max=8` | 2,863.8 | 5,276.7 | `1.843x` | 119.2 | 77.4 | all 7 checks ok |
| `seq 4k, batch 1` | 2,669.6 | 4,109.4 | `1.539x` | 66.7 | 56.3 | all 7 checks ok |
| `seq 4k, max=5` | 2,893.4 | 4,966.1 | `1.716x` | 136.6 | 84.4 | all 7 checks ok |
| `seq 8k, batch 1` | 2,734.7 | 4,228.1 | `1.546x` | 84.2 | 63.3 | all 7 checks ok |
| `seq 8k, max=2` | 2,811.6 | 4,497.0 | `1.599x` | 119.2 | 77.4 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,609.6 | 3,880.6 | `1.487x` | 119.2 | 77.4 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,150.7 | head only | OOM | 105.4 | fits on head only |

## How to reproduce

```bash
# Single-point reproduction (< 5 min from empty scratch root on 1x H200; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1

# Full 12-point, 3-repeat interleaved A/B sweep and manifest report
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/inkling2-mini-sft-lora-1gpu"
```

## What it builds on

- Halo `1.3.0` `halo/kernels/fused_glu.py`, `halo/models/attention/inkling2_relative_flex.py`, and Liger `liger_fused_linear_cross_entropy` shipped in the Halo container image.

## Limits

- Supervised-token head fusion runs on training and loss-only forwards when `skip_logits` is active; inference and explicit full-logits callers use the stock head path. At `seq 1k, batch 1` (`+15.0%`, `1.150x`) and `seq 2k, batch 1` (`+17.1%`, `1.171x`), host and router dispatch still contribute to small batch-1 steps compared with `+48.7%` to `+106.5%` (`1.487x` to `2.065x`) at larger token counts.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
