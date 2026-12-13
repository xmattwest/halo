# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: tokenization
- Reference row: mistral-small-4-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @xmattwest
- Branch of the public fork that holds the final code: `opt-mistral` on https://github.com/xmattwest/halo
- Writeup: https://xmattwest-halo-research-showcase.static.hf.space/opt-mistral/index.html
- Lovable showcase: https://agent-verifier-studio.lovable.app/opt-mistral

## What changed and why

Base Halo `1.3.0` takes `34.731s` to tokenize and `33.370s` to bake `100,000` `FineWeb-Edu` rows with `Mistral-Small-4-119B-2603` on `16` pinned `AMD EPYC Zen 3` CPUs. It reads Parquet on one thread, builds `1,000` Python `AddedToken` objects on load, and runs `coordinated_map(batched=False)` plus a `16`-worker filter pass over pickled lists. Full bakes then pack windows in Python via `trl.data_utils._pack_bfd` and write outputs through chunked `save_to_disk`.

I added a 5-module C99 pipeline totaling `1,508` lines across `unicode_tables.py`, `native_compile.py`, `parquet_snappy.py`, `tekken_bpe.py`, and `native_bpe_pack.py` under `halo/data/pipeline/`. Each process compiles the C99 units cold in parallel with `gcc -O1` and `ld.gold` into `$TMPDIR` and unlinks the shared libraries after load. `halo/data/preprocessed/prepare_dataset_tool.py` defers local tokenizer construction via `_LazyLocalTokenizer` with zero-copy `mmap` vocabulary sizing. It also starts split asynchronous compilation inside the measured clock: `halo_pq.so` builds as a 1-TU direct `-shared` library alongside parallel `halo_bpe.so` covering `7` units on tokenization or `8` with BFD on full bakes, all reaped before stage exit. `halo/data/sources/loading.py` decodes pruned Snappy Parquet string columns in one pass through per-thread `512 KB` L2 scratch buffers into `pa.foreign_buffer` arrays in `102.6 ms` warm.

In `halo/data/preprocessed/tokenization.py` and `halo/data/preprocessed/preparation.py`, `tekken_bpe.py` parses `tokenizer.json` merges across `16` `pthread` workers in `51.5 ms`. It encodes `64` ordered slices with single-scan mixed-ASCII AVX2 special-token scanning, SSE2 ASCII word scanning, hardware `_mm_crc32_u64` hashing, and an `8,192`-slot per-thread L1 word cache with inlined `ignore_merges` lookup ahead of a 2-way L2 cache. Encoding takes `293.5 ms` into zero-copy sliced `ChunkedArray` lists or `307.1 ms` into per-slice slabs. `native_bpe_pack.py` packs directly from those slabs into packed Arrow buffers in `21.5 ms` over a 3-level `64`-ary `__builtin_ctzll` bitset tree. `preparation.py` then writes unsharded text outputs directly via `pa.ipc.new_stream` in `69 ms`, remaining compatible with `datasets.load_from_disk`.


## Result

I ran `5` interleaved cold repeats per side after `1` discarded warm-up launch per side on `16` pinned physical CPUs (`CPUs 0-15`, `AMD EPYC Zen 3`, `AuthenticAMD family 25 model 1`) at commit `730516cb4cd4` against `base=db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Both `result.json` records sit in `competition/artifacts/mistral_tokenization_cpu16_result.json` and `competition/artifacts/mistral_data_processing_cpu16_result.json`.

- Primary row `mistral-small-4-tokenization-cpu16` over `100,000` rows and `104,641,091` tokens rises from `3,012,860.3` to `111,314,726.9 text-tokens/s`, a `36.9465x` gain (`+3594.65%`) with `1` of `1` points outside noise. Median clocked time drops from `34.731s` to `0.940s`, process-tree CPU usage drops from `416.63` to `8.93` CPU-seconds (`0.75` to `0.58` per pinned CPU-second), launch-to-exit median drops from `67.9s` to `30.7s` (`33.8s` clock saved vs `37.2s` launch saved, warm-up ratio `0.91`), and `batch_digests_sha256` matches `e9d042ae40e72f0aa2ef4b7bd7c3b31da081e2de6c58326f3dcd733cc5b410d9`.
- Companion row `mistral-small-4-data-processing-cpu16` at `max_length: 4096`, `packing_strategy: bfd`, and `append_eos: true` writes `22,345` packed rows and `91,192,682` tokens, rising from `2,996.7` to `91,324.2 rows/s` for a `30.4749x` gain (`+2947.49%`). Median clocked time drops from `33.370s` to `1.095s`, process-tree CPU usage drops from `356.22` to `9.51` CPU-seconds (`0.67` to `0.54` per pinned CPU-second), launch-to-exit median drops from `66.8s` to `32.4s` (`32.3s` clock saved vs `34.4s` launch saved, warm-up ratio `1.03`), and `batch_digests_sha256` matches `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`.

| Reference Row | Point | Base | Head | Unit | Speedup | Checks |
|---|---|---:|---:|---|---:|---|
| `mistral-small-4-tokenization-cpu16` | `whole sample` | 3,012,860.3 | 111,314,726.9 | `text-tokens/s` | `36.9465x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |
| `mistral-small-4-data-processing-cpu16` | `whole sample` | 2,996.7 | 91,324.2 | `rows/s` | `30.4749x` | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` ok |

## Platforms used

- **Modal:** Ran `0`-GPU, `16`-physical-CPU `public.ecr.aws/whitecircle/halo:hopper-1.3.0` containers with a persistent Volume for CPU test suites, stage profiling, and `5`-repeat interleaved `compare.py` benchmarks on both Mistral CPU16 rows.
- **Lovable:** Hosts the interactive technical writeup and benchmark explorer.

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

- The C99 fast path runs on single-process scratch raw-text bakes with `mode='text'`, `tokenizer_backend='hf'`, `split_special_tokens=False`, and `train_on_completions_only=False` when `gcc` or `cc` is on `PATH`. Measured split cold compilation into `$TMPDIR` takes `360` to `404 ms` (`231 ms` net wait after overlapping config and tokenizer setup) with zero cross-launch cache.
- The Snappy Parquet reader targets local single-row-group `BYTE_ARRAY` string tables, the C99 BPE encoder targets Tekken `Sequence([Split, ByteLevel])` layouts with a bounded-thread `backend_tokenizer.encode_batch` fallback for other fast tokenizers, and the bitset BFD packer supports `bfd` and `bfd_split` up to `seq_length <= 262,144`. Chat rendering, VLM processors, `gigatoken` proxy runs, and multi-rank callers use Halo's existing paths.

## Acknowledgment

- Rules read and accepted by: @xmattwest, 2026-12-02
