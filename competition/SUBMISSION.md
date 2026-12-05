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

`Muse-Glimmer-30B` has `29.78B` parameters, `52` text decoder layers, `hidden_size=6,656`, `intermediate_size=19,968`, and `vocab_size=202,048`. Stock Halo `1.3.0` runs it completely eager because `muse-glimmer-30b-sft-lora-1gpu.yaml` sets `use_liger_kernel: false` and `LIGER_FAMILY_SPECS` leaves `muse_glimmer` empty. We added `halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py`, wired at load time in `halo/model_loading/model_preparation.py` and warmed in `finalize_loaded_model`.

First, `muse_supervised_linear_softcap_ce` gathers supervised positions where `shift_labels != -100` in `2,048`-row chunks, fusing `0.196116135 * x` and `20 * tanh(x / 20)` in `bf16` with `fp32` cross-entropy without `[B, S, 202048]` logit planes. Second, `muse_rms_norm` fuses `fp32` `1 + w` sandwich norms at `eps=1e-5` and `eps=1e-8` plus unweighted norms across all `52` layers. Third, `muse_qk_norm_scale_rope`, `GluCombine.silu`, and `muse_sigmoid_mul` fuse contiguous `[B, S, H, D]` Q/K RMSNorm, `3.87` query scale, `39`-layer RoPE while leaving `13` NoPE layers unrotated, `19,968`-wide SwiGLU, and `4,096`-wide attention output gating across all `728` LoRA tensors and `383,385,600` trainable parameters.

Platforms used: Modal ran `1x NVIDIA H200` `141 GB` containers with a persistent Volume for parity tests, `7`-way bisection, `32k` fit checks, and the `12`-point `compare.py` sweep. Lovable hosts the interactive technical writeup and benchmark explorer.

## Result

We ran the full 12-point `muse-glimmer-30b-sft-lora-1gpu` sweep on `1x NVIDIA H200` (`141 GB`) with `3` interleaved repeats per side, `25` steps per launch, and `seed=42` against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The full `result.json` record is committed at `competition/artifacts/h200_full_12pt_result.json`.

- Geometric mean throughput across all `9` fitting points rises from `2,308.7` to `2,849.7 tokens/s/GPU`, a `1.2344x` (`+23.44%`) gain, with `8` of `9` points outside noise at `1.251x` to `1.284x` and `seq 1k, batch 1` rising `+7.6%` raw from `1,501.8` to `1,615.5 tokens/s/GPU` (`1.000x` clamped).
- At `seq 32k, batch 1` and `batch max`, stock Halo runs out of memory on `141 GB H200`, while `head` fits in `91.6 GiB` and trains at `2,983.3 tokens/s/GPU`.
- Peak allocated memory drops by `46.4 GiB` (`-37.0%`) from `125.3` to `78.9 GiB` at `seq 4k, batch 5`, by `37.2 GiB` (`-33.3%`) from `111.8` to `74.6 GiB` at `1k x 16` and `2k x 8`, by `37.1 GiB` (`-33.2%`) from `111.8` to `74.7 GiB` at `8k x 2` and `16k x 1`, and by `18.5 GiB` from `84.7` to `66.2 GiB` at `8k x 1`.
- Every repeat passes `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` with `728/728` stepped LoRA parameters matching the first base repeat; `compare.py measure --point 8192x1` drops from `139.9s` to `125.7s` and rises from `2,443.1` to `3,057.5 tokens/s/GPU` (`1.252x`) at `84.7` to `66.2 GiB` with identical `batch_digests_sha256`.

| Point | Base (`tokens/s/GPU`) | Head (`tokens/s/GPU`) | Speedup | Base GiB | Head GiB | Status |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,501.8 | 1,615.5 | `1.000x` (`+7.6%` within noise) | 61.1 | 58.8 | all 7 checks ok |
| `seq 1k, max=16` | 2,561.2 | 3,281.6 | `1.281x` | 111.8 | 74.6 | all 7 checks ok |
| `seq 2k, batch 1` | 2,142.8 | 2,752.0 | `1.284x` | 64.4 | 59.8 | all 7 checks ok |
| `seq 2k, max=8` | 2,544.8 | 3,250.2 | `1.277x` | 111.8 | 74.6 | all 7 checks ok |
| `seq 4k, batch 1` | 2,362.9 | 2,961.0 | `1.253x` | 71.2 | 61.9 | all 7 checks ok |
| `seq 4k, max=5` | 2,524.2 | 3,211.2 | `1.272x` | 125.3 | 78.9 | all 7 checks ok |
| `seq 8k, batch 1` | 2,442.4 | 3,060.7 | `1.253x` | 84.7 | 66.2 | all 7 checks ok |
| `seq 8k, max=2` | 2,489.6 | 3,152.1 | `1.266x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 16k, batch 1 & max=1` | 2,449.0 | 3,064.7 | `1.251x` | 111.8 | 74.7 | all 7 checks ok |
| `seq 32k, batch 1 & max=1` | OOM | 2,983.3 | head only | OOM | 91.6 | fits on head only |

## How to reproduce

```bash
# Single-point reproduction on 1x H200 (~5 min from empty scratch root; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1

# Full 12-point, 3-repeat interleaved A/B sweep and manifest report
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/muse-glimmer-30b-sft-lora-1gpu"
```

## What it builds on

- Nothing outside Halo `1.3.0` `halo/kernels/fused_glu.py` and Triton shipped in the Halo container image, matching `builds_on: []`.

## Limits

- Supervised-token chunked softcap cross-entropy runs on training and loss-only forwards when full logits are not requested on the `skip_logits` path; inference and explicit full-logits callers use the stock head path, and `DTensor` inputs under tensor parallelism fall back to upstream forwards. At `seq 1k, batch 1`, raw throughput rises `+7.6%` from `1,501.8` to `1,615.5 tokens/s/GPU`, which `compare.py` clamps to `1.000x` inside that small-batch point's `4*MAD` host-dispatch noise band, compared with `1.251x` to `1.284x` across all `8` points from `2,048` to `20,480` tokens.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
