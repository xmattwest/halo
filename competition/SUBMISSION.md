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

`Inkling-2-Mini` executes `48` decoder layer calls per forward pass because layers `6` through `17` repeat three times. Stock Halo `1.3.0` leaves its short causal convolutions, `B>=2` relative-bias FlexAttention loop, attention QKV clipping/RMS norms, sigmoid output gating, MoE top-8 router selection, single-adapter PEFT LoRA linears, softcapped expert SwiGLU, block and loop-message attention residuals, loop message gates, and `200,058`-column softcapped LM head on unbatched or eager `fp32` paths.

1. **Channel-last short convolutions and batched relative FlexAttention:** `halo/kernels/inkling2_conv.py` adds Triton `short_conv1d` and `dynamic_short_conv1d` operating directly on `[B, S, D]` while zeroing padding masks and packed-document boundary taps without `[B, D, S]` transposes or `unfold` buffers; `halo/models/attention/inkling2_relative_flex.py` batches `B>=2` relative-bias FlexAttention into a single compiled call instead of looping row by row.
2. **Attention projections, sigmoid output gating, post-linear router, and PEFT LoRA fusion:** `halo/kernels/inkling2_ops.py` fuses `sigmoid(gate.float()) * attn_output.float()` in `Inkling2[Loop]GatedOutputProjection`, fuses `L2Clip`, `ScaledL2Clip`, `LogScaledL2Clip`, `LogScale`, and `UnweightedRMSNorm` while writing contiguous `[B, H, S, D]` directly from `QueryProjection` and `KeyValueProjection`, and fuses post-linear `fp32` `[N, 128]` `sigmoid + bias + top8 + gather + renorm` in `TopKRouter` and `EPInkling2MoELayer` while keeping the `flat.float() @ weight.float().T` GEMM in `fp32`. `halo/kernels/peft_lora.py` (`HALO_FUSED_PEFT_LORA=1`) folds single-adapter `bf16` PEFT `Linear` `scaling * (h @ B.T) + base_out` and `dx` accumulation into in-place `addmm_` calls across all `120` adapted attention projections.
3. **Softcapped SwiGLU, loop residuals, message gates, and supervised softcap CE:** `halo/kernels/fused_glu.py` adds packed in-place `GluCombine.softcapped_silu` (`EPInkling2MoELayer`); `halo/kernels/inkling2_residual.py` fuses `BlockAttentionResidual`, `MessageAttentionResidual`, and packed `MessageGate` projections without `[B, S, blocks+1, H]` `fp32` stream stacks; and `halo/models/families/inkling2.py` scores only `shift_labels != -100` through chunked softcap linear cross-entropy, skipping masked prompt tokens and full-vocabulary `fp32` logit planes.

## Result

We ran the full 12-point `inkling2-mini-sft-lora-1gpu` sweep on `1x NVIDIA H200` (`141 GB`, `cpu=8.0`) with `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f52`. The full `result.json` record is committed at `competition/artifacts/h200_r3_full_12pt_result.json` (improving over Round 1's `1.3471x` in `competition/artifacts/h200_full_12pt_result.json` and Round 2's `1.5438x` in `competition/artifacts/h200_r2_full_12pt_result.json`).

- Geometric mean throughput across all `9` fitting points rises from `2,412.1` to `4,005.1 tokens/s/GPU` (`1.6604x`, `+66.04%`), with all `9` points outside noise and up to `2.313x` (`+131.3%`, `2,703.7` to `6,254.6 tokens/s/GPU`) at `seq 1k, batch 16`, `2.039x` (`+103.9%`, `2,874.4` to `5,861.7 tokens/s/GPU`) at `seq 2k, batch 8`, and `1.886x` (`+88.6%`, `2,902.6` to `5,475.1 tokens/s/GPU`) at `seq 4k, batch 5`.
- At `seq 32k, batch 1`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `104.7 GiB` and trains at `3,342.2 tokens/s/GPU`.
- Peak allocated memory drops by `52.7 GiB` (`136.6` to `83.9 GiB`, `-38.6%`) at `seq 4k, batch 5` and by `42.2 GiB` (`119.2` to `77.0 GiB`, `-35.4%`) at `1k x 16`, `2k x 8`, `8k x 2`, and `16k x 1`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, with `240/240` stepped parameters matching the first base repeat (`compare.py measure --point 8192x1` drops from `130.3s` to `98.0s`, `2,743.6` to `4,628.2 tokens/s/GPU`, `1.687x`, `84.2` to `63.1 GiB` with identical `batch_digests_sha256`). On Blackwell `1x B200`, Round 1 reaches `1.488x` at `seq 8k, batch 1` (`5,650.6` vs `3,798.0 tokens/s/GPU`, `84.2` to `64.1 GiB`; see `competition/artifacts/b200_prelim_2pt_result.json`).

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,076.1 | 1,289.3 | `1.198x` | 53.6 | 51.0 | all 7 checks ok |
| `seq 1k, max=16` | 2,703.7 | 6,254.6 | `2.313x` | 119.2 | 77.0 | all 7 checks ok |
| `seq 2k, batch 1` | 2,112.7 | 2,559.4 | `1.211x` | 58.0 | 52.8 | all 7 checks ok |
| `seq 2k, max=8` | 2,874.4 | 5,861.7 | `2.039x` | 119.2 | 77.0 | all 7 checks ok |
| `seq 4k, batch 1` | 2,677.0 | 4,233.9 | `1.582x` | 66.7 | 56.2 | all 7 checks ok |
| `seq 4k, max=5` | 2,902.6 | 5,475.1 | `1.886x` | 136.6 | 83.9 | all 7 checks ok |
| `seq 8k, batch 1` | 2,738.8 | 4,593.7 | `1.677x` | 84.2 | 63.1 | all 7 checks ok |
| `seq 8k, max=2` | 2,814.2 | 4,910.0 | `1.745x` | 119.2 | 77.0 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,612.2 | 4,191.8 | `1.605x` | 119.2 | 77.0 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,342.2 | head only | OOM | 104.7 | fits on head only |

## Platforms used

- **Modal:** Ran Round 3 kernel parity suites, single-load 8-way step-1 and 5-step bisection, and the complete 12-point, 3-repeat interleaved `compare.py` benchmark plus `8192x1` single-point reproduction on `1x NVIDIA H200` (`141 GB`, `cpu=8.0`, `~$20.8` Modal compute credits) backed by persistent Volume `halo-opt-inkling-scratch`, as well as cross-architecture `1x B200` (`1.488x`) and `2x B200` EP2 reference parity tests.
- **Hugging Face Jobs:** Ran Round 1 (`1.3471x`) and Round 2 (`1.5438x`) intermediate `1x H200` profiling and reference sweeps backed by a persistent HF Bucket cache.
- **Lovable:** Hosts the interactive technical writeup and per-shape benchmark explorer covering our `opt-inkling` kernel stack and companion `ft-inkling` forensic post-training submission on `thinkingmachines/Inkling-2-Mini`.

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

- Supervised-token head fusion runs on training and loss-only forwards when `skip_logits` is active; inference and explicit full-logits callers use the stock head path. Fused PEFT LoRA `Linear` activates for single-adapter `bf16`/`fp16` `nn.Linear` layers without custom hooks or DoRA, falling back to stock PEFT otherwise. At `seq 1k, batch 1` (`+19.8%`, `1.198x`) and `seq 2k, batch 1` (`+21.1%`, `1.211x`), fixed host and grouped-GEMM dispatch costs make up a larger share of step time than at larger token counts (`+58.2%` to `+131.3%`, `1.582x` to `2.313x`).

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
