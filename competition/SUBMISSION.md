# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `opt-inkling` on https://github.com/xmattwest/halo
- Writeup: https://xmattwest-halo-research-showcase.static.hf.space/opt-inkling/index.html
- Lovable showcase: https://agent-verifier-studio.lovable.app/opt-inkling

## What changed and why

`Inkling-2-Mini` executes `48` decoder layer calls per forward pass because layers `6` through `17` repeat three times. Stock Halo `1.3.0` leaves its short causal convolutions, `B>=2` relative-bias FlexAttention loop, attention QKV clipping/RMS norms, sigmoid output gating, MoE top-8 router selection, single-adapter PEFT LoRA linears, softcapped expert SwiGLU, block and loop-message attention residuals, loop message gates, and `200,058`-column softcapped LM head on unbatched or eager `fp32` paths.

1. **VRAM-budget-aware selective gradient checkpointing:** `halo/models/families/inkling2.py` inspects the GPU's available memory headroom and incoming token count (`B * S`) per forward pass on single-GPU runs with zero active dropout. Because the fused kernels cut peak memory by `35%` to `39%` under full checkpointing, idle HBM headroom lets `1k x 1`, `2k x 1`, and `4k x 1` bypass all `48` layer recomputes (`0%` recompute overhead), while `8k x 1` through `4k x 5` selectively bypass full-attention layers first and `32k x 1` retains full checkpointing at `104.7 GiB`.
2. **Channel-last short convolutions and batched relative FlexAttention:** `halo/kernels/inkling2_conv.py` adds Triton `short_conv1d` and `dynamic_short_conv1d` operating directly on `[B, S, D]` while zeroing padding masks and packed-document boundary taps without `[B, D, S]` transposes or `unfold` buffers; `halo/models/attention/inkling2_relative_flex.py` batches `B>=2` relative-bias FlexAttention into a single compiled call instead of looping row by row.
3. **Attention projections, sigmoid output gating, post-linear router, and PEFT LoRA fusion:** `halo/kernels/inkling2_ops.py` fuses `sigmoid(gate.float()) * attn_output.float()` in `Inkling2[Loop]GatedOutputProjection`, fuses `L2Clip`, `ScaledL2Clip`, `LogScaledL2Clip`, and `UnweightedRMSNorm` while writing contiguous `[B, H, S, D]` directly from `QueryProjection` and `KeyValueProjection`, and fuses post-linear `fp32` `[N, 128]` `sigmoid + bias + top8 + gather + renorm` in `TopKRouter` and `EPInkling2MoELayer` while keeping the `flat.float() @ weight.float().T` GEMM in `fp32`. `halo/kernels/peft_lora.py` (`HALO_FUSED_PEFT_LORA=1`) folds single-adapter `bf16` PEFT `Linear` `scaling * (h @ B.T) + base_out` and `dx` accumulation into in-place `addmm_` calls across all `120` adapted attention projections.
4. **Softcapped SwiGLU, loop residuals, message gates, and supervised softcap CE:** `halo/kernels/fused_glu.py` adds packed in-place `GluCombine.softcapped_silu` (`EPInkling2MoELayer`); `halo/kernels/inkling2_residual.py` fuses `BlockAttentionResidual`, `MessageAttentionResidual`, and packed `MessageGate` projections without `[B, S, blocks+1, H]` `fp32` stream stacks; and `halo/models/families/inkling2.py` scores only `shift_labels != -100` through chunked softcap linear cross-entropy, skipping masked prompt tokens and full-vocabulary `fp32` logit planes.

## Result

I ran the full 12-point `inkling2-mini-sft-lora-1gpu` sweep on `1x NVIDIA H200` (`141 GB`, `cpu=8.0`) with `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f52`. The full `result.json` record is committed at `competition/artifacts/h200_r4_full_12pt_result.json`. It improves over Round 1 (`1.3471x`), Round 2 (`1.5438x`), and Round 3 (`1.6604x`), while trimming net `halo/` diff size from `+3,978` to `+2,896` lines.

- Geometric mean throughput across all `9` fitting points rises from `2,416.3` to `4,686.2 tokens/s/GPU` (`1.9394x`, `+93.94%`), with all `9` points outside noise and speedups reaching `2.421x` (`+142.1%`, `2,707.6` to `6,555.1 tokens/s/GPU`) at `seq 1k, batch 16`, `2.164x` (`+116.4%`, `2,876.8` to `6,224.9 tokens/s/GPU`) at `seq 2k, batch 8`, `2.083x` (`+108.3%`, `2,682.7` to `5,588.4 tokens/s/GPU`) at `seq 4k, batch 1`, and `1.978x` (`+97.8%`, `2,906.8` to `5,749.4 tokens/s/GPU`) at `seq 4k, batch 5`.
- Small-batch throughput jumps from `1.198x` to `1.630x` at `seq 1k, batch 1` (`1,067.5` to `1,740.6 tokens/s/GPU`) and from `1.211x` to `1.712x` at `seq 2k, batch 1` (`2,129.8` to `3,646.8 tokens/s/GPU`).
- At `seq 32k, batch 1`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `104.7 GiB` and trains at `3,341.6 tokens/s/GPU`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, with `240/240` stepped parameters matching the first base repeat (`compare.py measure --point 8192x1` drops from `137.7s` to `99.6s`, `2,752.5` to `5,361.6 tokens/s/GPU`, `1.948x`, with identical `batch_digests_sha256`).

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,067.5 | 1,740.6 | `1.630x` | 53.6 | 66.4 | all 7 checks ok |
| `seq 1k, max=16` | 2,707.6 | 6,555.1 | `2.421x` | 119.2 | 123.7 | all 7 checks ok |
| `seq 2k, batch 1` | 2,129.8 | 3,646.8 | `1.712x` | 58.0 | 83.1 | all 7 checks ok |
| `seq 2k, max=8` | 2,876.8 | 6,224.9 | `2.164x` | 119.2 | 123.7 | all 7 checks ok |
| `seq 4k, batch 1` | 2,682.7 | 5,588.4 | `2.083x` | 66.7 | 116.8 | all 7 checks ok |
| `seq 4k, max=5` | 2,906.8 | 5,749.4 | `1.978x` | 136.6 | 132.3 | all 7 checks ok |
| `seq 8k, batch 1` | 2,751.7 | 5,350.5 | `1.944x` | 84.2 | 123.0 | all 7 checks ok |
| `seq 8k, max=2` | 2,822.7 | 5,317.6 | `1.884x` | 119.2 | 123.7 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,617.6 | 4,602.8 | `1.758x` | 119.2 | 123.7 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,341.6 | head only | OOM | 104.7 | fits on head only |

### Supplementary 1x NVIDIA B200 (Blackwell) check

I also ran the exact Round 4 code `f3163746a9ca` on `1x NVIDIA B200` with `180 GB` HBM across `seq 1k x 1`, `seq 8k x 1`, and `seq 4k x 5`. Using `3` interleaved repeats per side, `25` steps, and `seed=42`, `competition/artifacts/b200_r4_3pt_result.json` reaches a `1.996x` 3-point geometric mean with `3/3` points outside noise and all 7 checks passing.

| Point (`1x B200`) | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,170.8 | 1,990.9 | `1.701x` | 53.6 | 66.3 | all 7 checks ok |
| `seq 8k, batch 1` | 3,828.0 | 8,310.9 | `2.171x` | 84.2 | 167.9 | all 7 checks ok |
| `seq 4k, batch 5` | 3,950.9 | 8,505.0 | `2.153x` | 136.6 | 157.7 | all 7 checks ok |

## Platforms used

- **Modal:** Ran Round 3 and Round 4 kernel parity suites, single-load bisection, and the 12-point, 3-repeat `compare.py` benchmarks plus `8192x1` reproductions on `1x NVIDIA H200` (`141 GB`, `cpu=8.0`, `~$45.2` total Modal compute credits across R3, R4, and the R4 B200 refresh) backed by Volume `halo-opt-inkling-scratch`, plus the Round 4 3-point `1x B200` check at `1.996x` and `2x B200` EP2 parity tests.
- **Hugging Face Jobs:** Ran Round 1 (`1.3471x`) and Round 2 (`1.5438x`) intermediate `1x H200` profiling and reference sweeps backed by a persistent HF Bucket cache.
- **Lovable:** Hosts the interactive technical writeup and per-shape benchmark explorer covering my `opt-inkling` kernel stack and companion `ft-inkling` forensic post-training submission on `thinkingmachines/Inkling-2-Mini`.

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

- Supervised-token head fusion runs on training and loss-only forwards when `skip_logits` is active; inference and explicit full-logits callers use the stock head path. Fused PEFT LoRA `Linear` activates for single-adapter `bf16`/`fp16` `nn.Linear` layers without custom hooks or DoRA, falling back to stock PEFT otherwise. Selective gradient checkpointing runs only on single-GPU CUDA steps with zero active dropout and disables itself above `24,576` tokens per step so `32k x 1` remains at full checkpointing memory (`104.7 GiB`).

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
