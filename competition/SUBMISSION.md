# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: sft-step-time
- Reference row: muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `opt-meta` on https://github.com/xmattwest/halo
- Writeup: https://xmattwest-halo-research-showcase.static.hf.space/opt-meta/index.html
- Lovable showcase: https://agent-verifier-studio.lovable.app/opt-meta

## What changed and why

`Muse-Glimmer-30B` has `29.78B` parameters, `52` text decoder layers split across `13` global NoPE layers and `39` sliding-window RoPE layers, `hidden_size=6,656`, `intermediate_size=19,968`, and `vocab_size=202,048`. Stock Halo `1.3.0` runs it eager because `muse-glimmer-30b-sft-lora-1gpu.yaml` sets `use_liger_kernel: false` and `LIGER_FAMILY_SPECS` leaves `muse_glimmer` empty. On Hopper `sm_90`, `AdamWBF16` also stepped all `728` `bf16` LoRA tensors one tensor per launch, costing `1,456` pinned host-to-device copies and `728` Triton launches per step. Single-device dense training skipped deferred gradient clipping and ran `728` extra unvectorized `_foreach_mul_` `bf16` kernels per step, while `364` PEFT `LoraLinear` modules with `383,385,600` trainable parameters at `lora_dropout=0.05` allocated separate adapter scaling buffers under unconditional `52`-layer gradient checkpointing.

1. **Hopper multi-tensor `AdamWBF16` launch and single-device deferred gradient clipping:** Extending `_MULTI_TENSOR_LAUNCH_CAPABILITIES` in `halo/optimizers/adamw_bf16.py` to `(9, 0)` alongside `(10, 0)` and `(10, 3)` collapses `728` per-parameter Triton launches into `3` multi-tensor launches of up to `256` tensors per launch with identical TTGIR per-element dataflow and bit-for-bit Philox stochastic rounding. Installing `self._global_norm_clip("Single-device", ..., defer_to_optimizer=True)` in `halo/trainers/parallelism/mode_setup.py` folds clip scaling into `AdamWBF16.step()` with zero extra launches.
2. **VRAM-budget-aware selective gradient checkpointing under active `lora_dropout`:** Because the fused head and body kernels cut `4k x 5` peak VRAM by `46.4 GiB` under full checkpointing from `125.3` to `78.9 GiB`, `_build_selective_gc_plan` in `halo/models/families/muse_glimmer.py` inspects free HBM headroom and incoming `B * S` tokens per forward pass while accounting for active `lora_dropout=0.05` saved-mask memory. It disables `use_reentrant=False` checkpointing on reverse-ordered `full_attention` NoPE layers `[51, 47, ..., 3]` first, followed by reverse `sliding_attention` layers `[50, ..., 0]`. Because `use_reentrant=False` restores global Philox RNG state and `_FusedPeftLoraLinearFn` draws zero RNG values in backward, skipping checkpoint recomputation preserves bit-exact multi-step Philox RNG parity while eliminating `52/52` layer recomputes at `1k x 1`, `2k x 1`, and `4k x 1`, `24/52` at `8k x 1`, `10/52` across `16k`-token shapes, `7/52` at `4k x 5`, and `3/52` at `32k x 1`.
3. **Fused PEFT LoRA `addmm_` and `4,096`-row supervised softcap cross-entropy:** `_FusedPeftLoraLinearFn` in `halo/kernels/peft_lora.py` folds adapter `scaling` directly into in-place `out.addmm_(h, B.T, beta=1.0, alpha=scaling)` and `dx.addmm_` across all `364` `LoraLinear` projections while keeping `native_dropout` in identical `bf16` Philox RNG order. `muse_supervised_linear_softcap_ce` in `halo/kernels/muse_glimmer.py` gathers supervised rows where `shift_labels != -100` in `4,096`-row chunks at `BLOCK_V=8,192` and fuses `0.196116135 * x + 20 * tanh(x / 20)` in `bf16` with `fp32` cross-entropy without `[B, S, 202048]` logit planes.
4. **Sandwich RMSNorm + residual, Q/K norm + scale + 39-layer RoPE, SwiGLU, and sigmoid gating:** `muse_post_norm_add_pre_norm`, `muse_post_norm_add`, and `muse_rms_norm` fuse residual additions with `fp32` `1 + w` sandwich RMSNorms at `eps=1e-8` and `eps=1e-5` plus unweighted norms across `52` layers; `muse_qk_norm_scale_rope`, `GluCombine.silu`, and `muse_sigmoid_mul` fuse contiguous `[B, S, H, D]` Q/K RMSNorm, `3.87` query scale, `39`-layer split-half RoPE leaving `13` NoPE layers unrotated, `19,968`-wide SwiGLU, and `4,096`-wide attention output gating.

## Result

I ran the full 12-point `muse-glimmer-30b-sft-lora-1gpu` sweep on `1x NVIDIA H200` with `141 GB` and `8` pinned vCPUs using `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The full `result.json` record is committed at `competition/artifacts/h200_full_12pt_result.json`. Round 3 improves over Round 2 at `1.3166x` while adding `+115` net `halo/` lines on top of Round 2, for `+2,674` net `halo/` lines vs `base_commit`.

- Geometric mean throughput across all `9` fitting points rises from `2,297.8` to `3,867.2 tokens/s/GPU`, a `1.6830x` (`+68.30%`) gain with all `9` of `9` fitting points outside noise.
- Batch-1 speedups reach `2.506x` from `1,596.1` to `3,999.2 tokens/s/GPU` at `seq 1k, batch 1`, `2.163x` from `2,113.6` to `4,572.4 tokens/s/GPU` at `seq 2k, batch 1`, `2.021x` from `2,339.0` to `4,728.3 tokens/s/GPU` at `seq 4k, batch 1`, and `1.595x` from `2,418.6` to `3,858.5 tokens/s/GPU` at `seq 8k, batch 1`.
- High-batch and long-sequence speedups reach `1.460x` at `seq 1k, max=16`, `1.454x` at `seq 2k, max=8`, `1.442x` at `seq 8k, max=2`, `1.429x` at `seq 16k, batch 1 & max=1`, and `1.417x` at `seq 4k, max=5` with peak VRAM `6.7 GiB` below stock Halo (`125.3` to `118.6 GiB`).
- At `seq 32k, batch 1` and `batch max`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `113.3 GiB` and trains at `3,171.6 tokens/s/GPU`. Under full checkpointing, `32k x 1` uses `91.6 GiB` and `4k x 5` drops `46.4 GiB` to `78.9 GiB`, powering single-H200 `ft-meta` *NoPEGate* post-training in `62 GiB`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` with `728/728` stepped LoRA parameters matching the first base repeat; `compare.py measure --point 8192x1` drops from `140.4s` to `111.7s` and rises from `2,413.5` to `3,846.3 tokens/s/GPU` (`1.594x`) with identical `batch_digests_sha256` `99e025dbe7688a2e5a63f0159f2d9e836257c1b4756806c9c558ad7efa2c4573`.

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,596.1 | 3,999.2 | `2.506x` | 61.1 | 75.0 | all 7 checks ok |
| `seq 1k, max=16` | 2,529.1 | 3,693.6 | `1.460x` | 111.8 | 122.0 | all 7 checks ok |
| `seq 2k, batch 1` | 2,113.6 | 4,572.4 | `2.163x` | 64.4 | 92.3 | all 7 checks ok |
| `seq 2k, max=8` | 2,508.0 | 3,647.2 | `1.454x` | 111.8 | 122.0 | all 7 checks ok |
| `seq 4k, batch 1` | 2,339.0 | 4,728.3 | `2.021x` | 71.2 | 126.8 | all 7 checks ok |
| `seq 4k, max=5` | 2,485.7 | 3,521.1 | `1.417x` | 125.3 | 118.6 | all 7 checks ok |
| `seq 8k, batch 1` | 2,418.6 | 3,858.5 | `1.595x` | 84.7 | 125.9 | all 7 checks ok |
| `seq 8k, max=2` | 2,449.9 | 3,531.9 | `1.442x` | 111.8 | 122.0 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,422.0 | 3,461.0 | `1.429x` | 111.8 | 122.0 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,171.6 | head only | OOM | 113.3 | fits on head only |

## Platforms used

- **Modal:** Ran `8`-vCPU Stage-A `ruff` and `200`-test CPU verification containers plus `1x NVIDIA H200` (`141 GB`, `8` pinned vCPUs) containers on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` backed by persistent Modal Volume `halo-opt-meta-scratch` for Hopper `sm_90` `AdamWBF16`, PEFT LoRA, and Muse Glimmer Triton kernel parity tests, packing-isolation tests, single-load `Muse-Glimmer-30B` loss and gradient-norm bisection, `32k` OOM-to-fit verification, and the full 12-point, 3-repeat interleaved `compare.py` benchmark plus `8192x1` `measure` check.
- **Lovable:** Hosts the interactive technical writeup and per-shape benchmark explorer covering `opt-meta` and the companion `ft-meta` *NoPEGate* post-training entry on `meta-models/Muse-Glimmer-30B`.

## How to reproduce

```bash
# Single-point reproduction on 1x H200 (< 5 min from empty scratch root; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1

# Full 12-point, 3-repeat interleaved A/B sweep and manifest report
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/muse-glimmer-30b-sft-lora-1gpu"
```

## What it builds on

- Nothing outside Halo `1.3.0` (`halo/kernels/fused_glu.py`, `halo/optimizers/adamw_bf16.py`), `peft`, and Triton shipped in the Halo container image (`builds_on: []`).

## Limits

- Supervised-token chunked softcap cross-entropy runs on training and loss-only forwards when full logits are not requested on the `skip_logits` path; inference and explicit full-logits callers use the stock head path. VRAM-budget selective gradient checkpointing runs on single-GPU CUDA text-only non-cached training steps up to `32,768` tokens per micro-batch when `preserve_rng_state` is not disabled, falling back to full checkpointing on multi-GPU runs, multimodal vision or video rows, or larger token budgets. Fused PEFT LoRA linear and Muse Glimmer Triton kernels handle standard single-adapter `bf16`, `fp16`, and `fp32` tensors and fall back to upstream forwards for `DTensor` inputs under tensor parallelism, quantized `4`-bit/`8`-bit base weights, `fan_in_fan_out` adapters, or rank-decomposed `rslora`/`dora` variants.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
