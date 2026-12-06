# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: sft-step-time
- Reference row: muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

`Muse-Glimmer-30B` has `29.78B` parameters, `52` text decoder layers, `hidden_size=6,656`, `intermediate_size=19,968`, and `vocab_size=202,048`. Stock Halo `1.3.0` runs it eager because `muse-glimmer-30b-sft-lora-1gpu.yaml` sets `use_liger_kernel: false` and `LIGER_FAMILY_SPECS` leaves `muse_glimmer` empty. Meanwhile, `364` PEFT `LoraLinear` modules with `728` `bf16` tensors and `383,385,600` trainable parameters allocate separate adapter scaling and addition buffers on every projection. We added `halo/kernels/muse_glimmer.py`, `halo/kernels/peft_lora.py`, and `halo/models/families/muse_glimmer.py`, wired in `halo/model_loading/model_preparation.py` and `halo/model_loading/parallel/peft_setup.py` and warmed in `finalize_loaded_model`.

First, `_FusedPeftLoraLinearFn` fuses PEFT LoRA forward and backward across all `364` `LoraLinear` layers while keeping `native_dropout` in identical `bf16` Philox RNG order. It folds adapter `scaling` directly into `out.addmm_(h, B.T, beta=1.0, alpha=scaling)` and `dx.addmm_` without extra `[N, out]` temporaries. Second, `muse_supervised_linear_softcap_ce` gathers supervised rows where `shift_labels != -100` in `4,096`-row chunks at `BLOCK_V=8,192`. It fuses `0.196116135 * x` and `20 * tanh(x / 20)` in `bf16` with `fp32` cross-entropy without `[B, S, 202048]` logit planes. Third, `muse_post_norm_add_pre_norm`, `muse_post_norm_add`, and `muse_rms_norm` fuse residual additions with `fp32` `1 + w` sandwich RMSNorms at `eps=1e-8` and `eps=1e-5` plus unweighted norms across all `52` layers. Finally, `muse_qk_norm_scale_rope`, `GluCombine.silu`, and `muse_sigmoid_mul` fuse contiguous `[B, S, H, D]` Q/K RMSNorm, `3.87` query scale, `39`-layer RoPE (`13` NoPE layers unrotated), `19,968`-wide SwiGLU, and `4,096`-wide attention gating.

Platforms used: Modal ran `1x NVIDIA H200` `141 GB` containers (`8` pinned vCPUs) with a persistent Volume for parity tests, loss and gradient-norm bisection, `32k` fit checks, and the `12`-point `compare.py` sweep. Lovable hosts the interactive technical writeup and benchmark explorer.

## Result

We ran the full 12-point `muse-glimmer-30b-sft-lora-1gpu` sweep on `1x NVIDIA H200` (`141 GB`, `8` pinned vCPUs) with `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The full `result.json` record is committed at `competition/artifacts/h200_full_12pt_result.json`.

- Geometric mean throughput across all `9` fitting points rises from `2,338.1` to `3,078.4 tokens/s/GPU`, a `1.3166x` (`+31.66%`) gain with all `9` of `9` fitting points outside noise (`1.167x` at `seq 1k, batch 1` and `1.323x` to `1.352x` across `1k x 16` through `16k x 1`).
- At `seq 32k, batch 1` and `batch max`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `91.6 GiB` and trains at `3,136.4 tokens/s/GPU`.
- Peak allocated memory drops by `46.4 GiB` (`-37.0%`) from `125.3` to `78.9 GiB` at `seq 4k, batch 5`, by `37.1 GiB` (`-33.2%`) from `111.8` to `74.7 GiB` at `1k x 16`, `2k x 8`, `8k x 2`, and `16k x 1`, and by `18.5 GiB` from `84.7` to `66.2 GiB` at `8k x 1`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` with `728/728` stepped LoRA parameters matching the first base repeat; `compare.py measure --point 8192x1` drops from `132.4s` to `110.5s` and rises from `2,448.7` to `3,255.9 tokens/s/GPU` (`1.330x`) at `84.7` to `66.2 GiB` with identical `batch_digests_sha256`.

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,675.4 | 1,955.6 | `1.167x` | 61.1 | 58.8 | all 7 checks ok |
| `seq 1k, max=16` | 2,561.1 | 3,461.4 | `1.352x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 2k, batch 1` | 2,149.1 | 2,904.5 | `1.352x` | 64.4 | 59.8 | all 7 checks ok |
| `seq 2k, max=8` | 2,545.1 | 3,417.2 | `1.343x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 4k, batch 1` | 2,367.3 | 3,132.2 | `1.323x` | 71.2 | 61.9 | all 7 checks ok |
| `seq 4k, max=5` | 2,521.4 | 3,373.9 | `1.338x` | 125.3 | 78.9 | all 7 checks ok |
| `seq 8k, batch 1` | 2,446.2 | 3,254.9 | `1.331x` | 84.7 | 66.2 | all 7 checks ok |
| `seq 8k, max=2` | 2,487.5 | 3,314.3 | `1.332x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,449.4 | 3,240.9 | `1.323x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 3,136.4 | head only | OOM | 91.6 | fits on head only |

## How to reproduce

```bash
# Single-point reproduction on 1x H200 (~5 min from empty scratch root; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1

# Full 12-point, 3-repeat interleaved A/B sweep and manifest report
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/muse-glimmer-30b-sft-lora-1gpu"
```

## What it builds on

- Nothing outside Halo `1.3.0` `halo/kernels/fused_glu.py`, `peft`, and Triton shipped in the Halo container image (`builds_on: []`).

## Limits

- Supervised-token chunked softcap cross-entropy runs on training and loss-only forwards when full logits are not requested on the `skip_logits` path; inference and explicit full-logits callers use the stock head path. Fused PEFT LoRA linear and Muse Glimmer Triton kernels handle standard single-adapter `bf16`, `fp16`, and `fp32` tensors and fall back to upstream forwards for `DTensor` inputs under tensor parallelism, quantized `4`-bit/`8`-bit base weights, `fan_in_fan_out` adapters, or rank-decomposed `rslora`/`dora` variants.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
