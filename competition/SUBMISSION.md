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

`Inkling-2-Mini` runs 48 decoder layer calls per forward because layers 6 through 17 repeat three times. Stock Halo 1.3.0 leaves its softcapped expert SwiGLU, block and loop-message attention residuals, loop message gates, and `200,058`-column softcapped LM head on eager `fp32` paths. First, we added packed in-place Triton `GluCombine.softcapped_silu` in `halo/kernels/fused_glu.py` and wired it into `EPInkling2MoELayer`. Second, we wrote fused Triton forward and backward kernels in `halo/kernels/inkling2_residual.py` for `BlockAttentionResidual`, `MessageAttentionResidual`, and `MessageGate`, removing `fp32` `[B, S, blocks+1, H]` HBM stream stacks. Third, we added supervised-token chunked softcap linear cross-entropy in `halo/models/families/inkling2.py` to skip masked prompt tokens and eliminate full-vocabulary `fp32` logit and `tanh` planes. All kernels pre-warm at model load and preserve exact micro-batch digests and loss trajectories.

## Result

We ran the full 12-point `inkling2-mini-sft-lora-1gpu` sweep on `1x NVIDIA H200` with 3 interleaved repeats per side, 25 steps per launch, and `seed=42` against `base=db5cca3f2f52`. The full `result.json` record is committed at `competition/artifacts/h200_full_12pt_result.json`.

- Geometric mean throughput across all 9 fitting points rises from `2,441.0` to `3,288.3 tokens/s/GPU` (`1.3471x`, `+34.71%`), with all 9 points outside noise.
- At `seq 32k, batch 1`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `108.7 GiB` and trains at `3,004.3 tokens/s/GPU`.
- Peak allocated memory drops by `50.2 GiB` (`136.6` to `86.4 GiB`) at `seq 4k, batch 5` and by `40.2 GiB` (`119.2` to `79.0 GiB`) at `1k x 16`, `2k x 8`, `8k x 2`, and `16k x 1`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, with `240/240` stepped parameters matching the first base repeat. On Blackwell `1x B200`, `seq 8k, batch 1` reaches `1.488x` (`5,650.6` vs `3,798.0 tokens/s/GPU`, `84.2` to `64.1 GiB`; see `competition/artifacts/b200_prelim_2pt_result.json`).

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,155.3 | 1,208.8 | `1.046x` | 53.6 | 51.1 | all 7 checks ok |
| `seq 1k, max=16` | 2,708.5 | 3,856.4 | `1.424x` | 119.2 | 79.0 | all 7 checks ok |
| `seq 2k, batch 1` | 2,180.9 | 2,382.3 | `1.092x` | 58.0 | 53.0 | all 7 checks ok |
| `seq 2k, max=8` | 2,868.6 | 4,198.5 | `1.464x` | 119.2 | 79.0 | all 7 checks ok |
| `seq 4k, batch 1` | 2,678.7 | 3,842.5 | `1.434x` | 66.7 | 56.7 | all 7 checks ok |
| `seq 4k, max=5` | 2,902.9 | 4,246.4 | `1.463x` | 136.6 | 86.4 | all 7 checks ok |
| `seq 8k, batch 1` | 2,744.0 | 3,958.1 | `1.442x` | 84.2 | 64.1 | all 7 checks ok |
| `seq 8k, max=2` | 2,817.3 | 4,075.3 | `1.447x` | 119.2 | 79.0 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,614.7 | 3,662.9 | `1.401x` | 119.2 | 79.0 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,004.3 | head only | OOM | 108.7 | fits on head only |

## How to reproduce

```bash
# Single-point reproduction (< 5 min from empty scratch root on 1x H200; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1

# Full 12-point, 3-repeat interleaved A/B sweep and manifest report
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/inkling2-mini-sft-lora-1gpu"
```

## What it builds on

- Halo 1.3.0 `halo/kernels/fused_glu.py` and Liger `liger_fused_linear_cross_entropy` shipped in the Halo container image.

## Limits

- Supervised-token head fusion runs on training and loss-only forwards when `skip_logits` is active; inference and explicit full-logits callers use the stock head path. At `seq 1k, batch 1`, host and router dispatch bound the step, keeping the gain at `+4.6%` compared with `+40.1%` to `+46.4%` at larger token counts.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
