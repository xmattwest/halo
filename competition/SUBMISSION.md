# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: tokenization
- Reference row: mistral-small-4-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Base Halo `1.3.0` takes `21.847s` to tokenize and `22.236s` to bake `100,000` `FineWeb-Edu` rows with `Mistral-Small-4-119B-2603` on `16` pinned CPUs. It reads Parquet on one thread, builds `1,000` Python `AddedToken` objects on load, runs `coordinated_map(batched=False)` plus a second `16`-worker filter pass over pickled lists, and packs windows in Python via `trl.data_utils._pack_bfd`.

We added a 4-unit C99 helper in `halo/data/pipeline/native_bpe_pack.py` and `halo/data/pipeline/unicode_tables.py`, compiled cold into `$TMPDIR` and unlinked per process. `halo/data/preprocessed/prepare_dataset_tool.py` defers local tokenizer construction via `_LazyLocalTokenizer`, `halo/model_loading/tokenizer_backend.py` unwraps it when needed, and `halo/data/sources/loading.py` decodes Snappy Parquet string pages across `16` `pthread` workers into zero-copy `pa.foreign_buffer` arrays.

In `halo/data/preprocessed/tokenization.py`, a `16`-`pthread` C99 Tekken encoder applies Unicode 16.0 category flags, zero-scratch ASCII pre-tokenization, `AddedToken` trie matching, `4 MB` L3-resident vocabulary tables, `512 KB` per-thread L2 word caches, cached-rank BPE merges, and inline empty-row filtering directly into `int32` Arrow lists. In `halo/data/pipeline/coordinated_map.py`, a `16`-`pthread` batched BFD packer uses counting sort, FIFO bin queues, and a 3-level `64`-ary `__builtin_ctzll` bitset tree to match `_pack_bfd` bit-for-bit.

Platforms used: Modal ran `0`-GPU, `16`-physical-CPU `public.ecr.aws/whitecircle/halo:hopper-1.3.0` containers with a persistent Volume for CPU test suites, stage profiling, and `5`-repeat interleaved `compare.py` benchmarks on both Mistral CPU16 rows. Lovable hosts the interactive technical writeup and benchmark explorer.

## Result

We ran `5` interleaved cold repeats per side after `1` discarded warm-up launch per side on `16` pinned physical CPUs (`CPUs 0-15`, `AMD EPYC Zen 4`, `AuthenticAMD family 25 model 17`) against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Both `result.json` records sit in `competition/artifacts/mistral_tokenization_cpu16_result.json` and `competition/artifacts/mistral_data_processing_cpu16_result.json`.

- Primary row `mistral-small-4-tokenization-cpu16` over `100,000` rows and `104,641,091` tokens rises from `4,789,824.7` to `107,349,972.9 text-tokens/s`, a `22.4121x` gain (`+2141.21%`) with `1` of `1` points outside noise. Median clocked time drops from `21.847s` to `0.975s`, process-tree CPU usage drops from `246.29` to `8.02` CPU-seconds (`0.71` to `0.51` per pinned CPU-second), launch-to-exit median drops from `40.8s` to `20.1s` (`20.9s` clock saved vs `20.7s` launch saved, warm-up ratio `1.00`), and `batch_digests_sha256` matches `e9d042ae40e72f0aa2ef4b7bd7c3b31da081e2de6c58326f3dcd733cc5b410d9`.
- Companion row `mistral-small-4-data-processing-cpu16` at `max_length: 4096`, `packing_strategy: bfd`, and `append_eos: true` writes `22,345` packed rows and `91,192,682` tokens, rising from `4,497.2` to `91,827.4 rows/s` for a `20.4187x` gain (`+1941.87%`). Median clocked time drops from `22.236s` to `1.089s`, process-tree CPU usage drops from `238.76` to `8.04` CPU-seconds (`0.67` to `0.46` per pinned CPU-second), launch-to-exit median drops from `40.1s` to `19.7s` (`21.1s` clock saved vs `20.4s` launch saved, warm-up ratio `1.16`), and `batch_digests_sha256` matches `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`.

| Reference Row | Point | Base | Head | Unit | Speedup | Checks |
|---|---|---:|---:|---|---:|---|
| `mistral-small-4-tokenization-cpu16` | `whole sample` | 4,789,824.7 | 107,349,972.9 | `text-tokens/s` | `22.4121x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |
| `mistral-small-4-data-processing-cpu16` | `whole sample` | 4,497.2 | 91,827.4 | `rows/s` | `20.4187x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |

## How to reproduce

```bash
# Single-launch reproduction (< 3 min from an empty scratch root and HF cache on 16 CPUs; identical batch_digests_sha256 on base and head)
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16

# Full 5-repeat interleaved A/B benchmark and manifest report (tokenization and full data-processing bake)
python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --repeats 5 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/mistral-small-4-tokenization-cpu16"
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --repeats 5 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/reference/results/mistral-small-4-data-processing-cpu16"
```

Needs `0` GPUs (`run.gpus: 1` per the preparation-row manifest rule) and `16` pinned CPUs on `AMD EPYC Zen 4`, taking `3` minutes from an empty cache or `20s` per warm-cache launch.

## What it builds on

- Nothing external (`builds_on: []`). It integrates with Halo `1.3.0` dataset preparation, coordinated map and pack helpers, and tokenizer backend resolution.

## Limits

- The C99 fast path runs on single-process scratch raw-text bakes with `mode='text'`, `tokenizer_backend='hf'`, `split_special_tokens=False`, and `train_on_completions_only=False` when `gcc` or `cc` is on `PATH`. Cold compilation into `$TMPDIR` takes about `140 ms` per process with zero cross-launch cache.
- The Snappy Parquet reader targets local single-row-group `BYTE_ARRAY` string tables, the C99 BPE encoder targets Tekken `Sequence([Split, ByteLevel])` layouts with a bounded-thread `backend_tokenizer.encode` fallback for other fast tokenizers, and the bitset BFD packer supports `bfd` and `bfd_split` up to `seq_length <= 262,144`. Chat rendering, VLM processors, `gigatoken` proxy runs, and multi-rank callers use Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
