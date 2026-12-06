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

Base Halo `1.3.0` takes `29.352s` to tokenize and `32.254s` to bake `100,000` `FineWeb-Edu` rows with `Mistral-Small-4-119B-2603` on `16` pinned `AMD EPYC Zen 3` CPUs. It reads Parquet on one thread, builds `1,000` Python `AddedToken` objects on load, runs `coordinated_map(batched=False)` plus a second `16`-worker filter pass over pickled lists, and packs windows in Python via `trl.data_utils._pack_bfd`.

We added a 5-module C99 pipeline (`1,699` lines across `unicode_tables.py`, `native_compile.py`, `parquet_snappy.py`, `tekken_bpe.py`, and `native_bpe_pack.py` under `halo/data/pipeline/`), compiled cold in parallel with `gcc -O1` and `ld.gold` into `$TMPDIR` and unlinked per process. `halo/data/preprocessed/prepare_dataset_tool.py` defers local tokenizer construction via `_LazyLocalTokenizer` with zero-copy `mmap` vocabulary sizing and starts asynchronous C99 compilation inside the measured clock (`8` units on tokenization, `9` with BFD on full bakes, all reaped before stage exit). `halo/data/sources/loading.py` decodes Snappy Parquet string pages in one pass through per-thread `512 KB` L2 scratch buffers directly into `pa.foreign_buffer` arrays (`110.8 ms` warm).

In `halo/data/preprocessed/tokenization.py` and `halo/data/preprocessed/preparation.py`, `tekken_bpe.py` parses `tokenizer.json` merges across `16` `pthread` workers (`41.3 ms`) and encodes `64` ordered slices with AVX2 special-token scanning, SSE2 ASCII word scanning, hardware `_mm_crc32_u64` hashing, per-thread `64 KB` L1 and `512 KB` 2-way L2 word caches probed ahead of `ignore_merges` vocabulary lookup, and hoisted segment bounds checks (`358.1 ms` into zero-copy sliced `ChunkedArray` lists, `373.7 ms` into per-slice slabs). `native_bpe_pack.py` then packs directly from those slabs into packed Arrow buffers (`33.3 ms`) over a 3-level `64`-ary `__builtin_ctzll` bitset tree without an intermediate flat token copy.

Platforms used: Modal ran `0`-GPU, `16`-physical-CPU `public.ecr.aws/whitecircle/halo:hopper-1.3.0` containers with a persistent Volume for CPU test suites, stage profiling, and `5`-repeat interleaved `compare.py` benchmarks on both Mistral CPU16 rows. Lovable hosts the interactive technical writeup and benchmark explorer.

## Result

We ran `5` interleaved cold repeats per side after `1` discarded warm-up launch per side on `16` pinned physical CPUs (`CPUs 0-15`, `AMD EPYC Zen 3`, `AuthenticAMD family 25 model 1`) at commit `308aa35cba174c0d217f362184e6d2095458e460` against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Both `result.json` records sit in `competition/artifacts/mistral_tokenization_cpu16_result.json` and `competition/artifacts/mistral_data_processing_cpu16_result.json`.

- Primary row `mistral-small-4-tokenization-cpu16` over `100,000` rows and `104,641,091` tokens rises from `3,565,004.5` to `123,430,702.4 text-tokens/s`, a `34.6229x` gain (`+3362.29%`) with `1` of `1` points outside noise. Median clocked time drops from `29.352s` to `0.848s`, process-tree CPU usage drops from `328.16` to `8.33` CPU-seconds (`0.71` to `0.62` per pinned CPU-second), launch-to-exit median drops from `56.6s` to `28.5s` (`28.5s` clock saved vs `28.1s` launch saved, warm-up ratio `1.14`), and `batch_digests_sha256` matches `e9d042ae40e72f0aa2ef4b7bd7c3b31da081e2de6c58326f3dcd733cc5b410d9`.
- Companion row `mistral-small-4-data-processing-cpu16` at `max_length: 4096`, `packing_strategy: bfd`, and `append_eos: true` writes `22,345` packed rows and `91,192,682` tokens, rising from `3,100.4` to `90,991.8 rows/s` for a `29.3485x` gain (`+2834.85%`). Median clocked time drops from `32.254s` to `1.099s`, process-tree CPU usage drops from `353.54` to `9.59` CPU-seconds (`0.68` to `0.55` per pinned CPU-second), launch-to-exit median drops from `58.6s` to `29.5s` (`31.1s` clock saved vs `29.1s` launch saved, warm-up ratio `0.97`), and `batch_digests_sha256` matches `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`.

| Reference Row | Point | Base | Head | Unit | Speedup | Checks |
|---|---|---:|---:|---|---:|---|
| `mistral-small-4-tokenization-cpu16` | `whole sample` | 3,565,004.5 | 123,430,702.4 | `text-tokens/s` | `34.6229x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |
| `mistral-small-4-data-processing-cpu16` | `whole sample` | 3,100.4 | 90,991.8 | `rows/s` | `29.3485x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |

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

Needs `0` GPUs (`run.gpus: 1` per the preparation-row manifest rule) and `16` pinned CPUs on `AMD EPYC Zen 3`, taking `3` minutes from an empty cache or `28s` per warm-cache launch.

## What it builds on

- Nothing external (`builds_on: []`). It integrates with Halo `1.3.0` dataset preparation, coordinated map and pack helpers, and tokenizer backend resolution.

## Limits

- The C99 fast path runs on single-process scratch raw-text bakes with `mode='text'`, `tokenizer_backend='hf'`, `split_special_tokens=False`, and `train_on_completions_only=False` when `gcc` or `cc` is on `PATH`. Measured parallel cold compilation into `$TMPDIR` takes `359` to `405 ms` (`244 ms` net wait after overlapping config and tokenizer setup) with zero cross-launch cache.
- The Snappy Parquet reader targets local single-row-group `BYTE_ARRAY` string tables, the C99 BPE encoder targets Tekken `Sequence([Split, ByteLevel])` layouts with a bounded-thread `backend_tokenizer.encode_batch` fallback for other fast tokenizers, and the bitset BFD packer supports `bfd` and `bfd_split` up to `seq_length <= 262,144`. Chat rendering, VLM processors, `gigatoken` proxy runs, and multi-rank callers use Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
