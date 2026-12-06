"""Parallel cold C99 compiler, process-safe async preloader, and zero-copy Arrow buffer bridge."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from halo.data.pipeline.unicode_tables import tekken_unicode_categories

logger = logging.getLogger(__name__)
_compile_state: dict[str, Any] = {}
_proc_lock = threading.Lock()

C_NATIVE_HEADER = r"""
#ifndef HALO_NATIVE_H
#define HALO_NATIVE_H
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define HALO_INLINE static inline __attribute__((always_inline))
#define HALO_EXPORT __attribute__((visibility("default")))
#if defined(__x86_64__) && defined(__GNUC__)
typedef char v16qi __attribute__((vector_size(16)));
typedef signed char v16i8 __attribute__((vector_size(16)));
typedef signed char v16i8_u __attribute__((vector_size(16), aligned(1)));
typedef char v32qi __attribute__((vector_size(32)));
typedef char v32qi_u __attribute__((vector_size(32), aligned(1)));
typedef unsigned short v16u16 __attribute__((vector_size(32)));
HALO_INLINE v16i8 halo_splat16i(int8_t c) { return (v16i8){c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c}; }
HALO_INLINE v32qi halo_splat32c(char c) { return (v32qi){c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c}; }
#endif
enum { F_U = 1u, F_W = 2u, F_N = 4u, F_WS = 8u, F_CRLF = 16u, F_P = 32u, F_Q = 64u, F_CRLF_SLASH = 128u };
extern uint8_t g_uflags[0x110000]; extern int g_uflags_ready;
void *halo_aligned_alloc64(size_t size); HALO_EXPORT void halo_free(void *ptr); HALO_EXPORT void halo_set_unicode_cats(const uint8_t *cats);
HALO_INLINE uint32_t halo_hash_bytes(const uint8_t *p, uint32_t len) {
#if defined(__x86_64__) && defined(__SSE4_2__)
    uint64_t crc = 0x9E3779B9u ^ len;
    if (__builtin_expect(len <= 8u, 1)) {
        if (len >= 4u) { uint32_t a, b; memcpy(&a, p, 4); memcpy(&b, p + len - 4u, 4); crc = __builtin_ia32_crc32di(crc, ((uint64_t)b << 32) | a); }
        else if (len >= 2u) { uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[len - 1u] << 16); crc = __builtin_ia32_crc32si((uint32_t)crc, v); }
        else if (len == 1u) crc = __builtin_ia32_crc32qi((uint32_t)crc, p[0]);
    } else if (__builtin_expect(len <= 16u, 1)) {
        uint64_t a, b; memcpy(&a, p, 8); memcpy(&b, p + len - 8u, 8); crc = __builtin_ia32_crc32di(__builtin_ia32_crc32di(crc, a), b);
    } else {
        for (; len >= 8u; p += 8, len -= 8) { uint64_t v; memcpy(&v, p, 8); crc = __builtin_ia32_crc32di(crc, v); }
        if (len >= 4u) { uint32_t v; memcpy(&v, p, 4); crc = __builtin_ia32_crc32si((uint32_t)crc, v); p += 4; len -= 4; }
        while (len-- > 0u) crc = __builtin_ia32_crc32qi((uint32_t)crc, *p++);
    }
    uint32_t h = (uint32_t)crc; h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; return h ? h : 1u;
#else
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)len * 0xBF58476D1CE4E5B9ull);
    for (; len >= 8u; p += 8, len -= 8) { uint64_t v; memcpy(&v, p, 8); h = (h ^ v) * 0x94D049BB133111EBull; }
    for (uint32_t i = 0; i < len; i++) h = (h ^ p[i]) * 0x100000001B3ull; uint32_t r = (uint32_t)(h ^ (h >> 32)); return r ? r : 1u;
#endif
}
HALO_INLINE uint64_t hash_pair64(uint64_t pair) { pair ^= pair >> 33; pair *= 0xff51afd7ed558ccdull;
    pair ^= pair >> 33; pair *= 0xc4ceb9fe1a85ec53ull; pair ^= pair >> 33; return pair ? pair : 1ull; }
typedef struct { uint32_t hash32, str_off; uint16_t len; uint8_t inline2[2]; int32_t id; } VocabSlot;
typedef struct { uint64_t pair; uint32_t rank_plus1; int32_t new_id; } MergeSlot;
typedef struct { uint16_t child[256]; int32_t tok_id; } AddedTrieNode;
typedef struct { int16_t cp_to_byte[512]; int32_t byte_id[256], ascii_pair_id[16384]; uint8_t *str_arena; size_t arena_used, arena_cap;
    VocabSlot *vocab_ht; uint32_t vocab_mask, max_vocab_len; MergeSlot *merge_ht; uint32_t merge_mask;
    AddedTrieNode *trie; int32_t trie_count, trie_cap; uint8_t added_first[256], added_nibble_lut[16], added_starters[4];
    int n_added_starters, has_non_ascii_added; uint8_t *is_special_id; int32_t special_cap, ignore_merges, vocab_size; } TekkenBPE;
HALO_INLINE int vocab_slot_matches(const TekkenBPE *bpe, const VocabSlot *s, const uint8_t *bytes, uint32_t len) {
    if (len <= 2u) return (len == 0u) || (s->inline2[0] == bytes[0] && (len == 1u || s->inline2[1] == bytes[1]));
    if (s->inline2[0] != bytes[0] || s->inline2[1] != bytes[1]) return 0;
    return memcmp(bpe->str_arena + s->str_off + 2u, bytes + 2u, len - 2u) == 0; }
HALO_INLINE int32_t vocab_lookup(const TekkenBPE *bpe, uint32_t h32, const uint8_t *bytes, uint32_t len) {
    if (len > 65535u) return -1; for (uint32_t idx = h32 & bpe->vocab_mask;; idx = (idx + 1u) & bpe->vocab_mask) {
        const VocabSlot *s = &bpe->vocab_ht[idx]; if (s->hash32 == 0u) return -1;
        if (s->hash32 == h32 && s->len == (uint16_t)len && vocab_slot_matches(bpe, s, bytes, len)) return s->id; } }
HALO_INLINE uint32_t merge_lookup(const TekkenBPE *bpe, int32_t a, int32_t b, int32_t *out_new_id) {
    uint64_t pair = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    for (uint32_t idx = (uint32_t)hash_pair64(pair) & bpe->merge_mask;; idx = (idx + 1u) & bpe->merge_mask) {
        const MergeSlot *m = &bpe->merge_ht[idx]; if (m->rank_plus1 == 0u) return UINT32_MAX;
        if (m->pair == pair) { *out_new_id = m->new_id; return m->rank_plus1 - 1u; } } }
enum { L1_WCACHE_SLOTS = 8192u, L1_WCACHE_MAX_B = 14u, L1_WCACHE_MAX_IDS = 3u, L2_WCACHE_SETS = 512u, L2_WCACHE_MAX_B = 28u, L2_WCACHE_MAX_IDS = 7u };
typedef struct { uint32_t hash32; uint8_t byte_len, n_ids, bytes[L1_WCACHE_MAX_B]; int32_t ids[L1_WCACHE_MAX_IDS]; } WordCacheL1Slot;
typedef struct { uint32_t hash32; uint16_t byte_len, n_ids; uint8_t bytes[L2_WCACHE_MAX_B]; int32_t ids[L2_WCACHE_MAX_IDS]; } WordCacheL2Slot;
typedef struct { int32_t id, prev, next; uint32_t ver, rank; int32_t new_id; } BpeSym;
typedef struct { uint64_t key; int32_t right_pos, new_id; uint32_t left_ver, right_ver; } HeapNode;
typedef struct { int32_t *ids; size_t used, cap, cp_cap, sym_cap; uint8_t *flags_buf; uint32_t *boff_buf;
    BpeSym *syms; HeapNode *heap; WordCacheL1Slot *wcache_l1; WordCacheL2Slot *wcache_l2; } ThreadScratch;
typedef struct { int32_t **slice_vals; int32_t n_slices, kept_rows; const int32_t **doc_ptrs; uint32_t *doc_lens; int64_t total_tokens; } TokenSlabs;
HALO_INLINE int halo_bytes_eq(const uint8_t *a, const uint8_t *b, uint32_t len) {
    if (__builtin_expect(len <= 8u, 1)) {
        if (len >= 4u) { uint32_t a0, b0, a1, b1; memcpy(&a0, a, 4); memcpy(&b0, b, 4); memcpy(&a1, a + len - 4u, 4); memcpy(&b1, b + len - 4u, 4); return ((a0 ^ b0) | (a1 ^ b1)) == 0u; }
        return ((a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[len - 1u] ^ b[len - 1u])) == 0u; }
    if (__builtin_expect(len <= 16u, 1)) { uint64_t a0, b0, a1, b1; memcpy(&a0, a, 8); memcpy(&b0, b, 8); memcpy(&a1, a + len - 8u, 8); memcpy(&b1, b + len - 8u, 8); return ((a0 ^ b0) | (a1 ^ b1)) == 0ull; }
    uint64_t a0, b0, a1, b1, a2, b2, a3, b3; memcpy(&a0, a, 8); memcpy(&b0, b, 8); memcpy(&a1, a + 8, 8); memcpy(&b1, b + 8, 8);
    memcpy(&a2, a + len - 16u, 8); memcpy(&b2, b + len - 16u, 8); memcpy(&a3, a + len - 8u, 8); memcpy(&b3, b + len - 8u, 8);
    return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0ull; }
HALO_INLINE void halo_ensure_ids(ThreadScratch *sc, size_t extra) { if (__builtin_expect(sc->used + extra > sc->cap, 0)) {
        size_t ncap = sc->cap * 2u + extra + 1024u; int32_t *ni = (int32_t *)halo_aligned_alloc64(ncap * sizeof(int32_t));
        if (!ni) abort(); if (sc->used) memcpy(ni, sc->ids, sc->used * sizeof(int32_t)); free(sc->ids); sc->ids = ni; sc->cap = ncap; } }
HALO_INLINE void halo_store_wcache(WordCacheL1Slot *l1, WordCacheL2Slot *l2_set, uint32_t h32, const uint8_t *bytes, uint32_t len, const int32_t *ids, uint32_t n) {
    if (l1 && n <= L1_WCACHE_MAX_IDS) { l1->hash32 = h32; l1->byte_len = (uint8_t)len; l1->n_ids = (uint8_t)n;
        memcpy(l1->bytes, bytes, len); for (uint32_t i = 0; i < n; i++) l1->ids[i] = ids[i]; return; }
    if (l2_set && n <= L2_WCACHE_MAX_IDS) { WordCacheL2Slot *s = &l2_set[(h32 >> 21) & 1u];
        s->hash32 = h32; s->byte_len = (uint16_t)len; s->n_ids = (uint16_t)n;
        memcpy(s->bytes, bytes, len); memcpy(s->ids, ids, (size_t)n * sizeof(int32_t)); } }
int halo_parse_json_utf8_str(const uint8_t **pp, const uint8_t *end, uint8_t *dst, uint32_t dst_cap, uint32_t *out_len);
int halo_bytelevel_utf8_to_raw(const TekkenBPE *bpe, const uint8_t *utf8, uint32_t ulen, uint8_t *raw, uint32_t *rlen);
void halo_free_tekken_bpe(TekkenBPE *bpe);
TekkenBPE *halo_load_tekken_vocab_prefix(const uint8_t *map, size_t file_size, int ignore_merges, const uint8_t *added_blob, int32_t added_count, const uint8_t **out_merges_body);
void halo_encode_bpe_miss(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *bytes, uint32_t len, uint32_t h32, WordCacheL1Slot *l1, WordCacheL2Slot *l2_set);
static const uint8_t __attribute__((unused)) k_ascii_flags[128] = { 96,96,96,96,96,96,96,96,96,40,152,40,40,152,96,96,96,96,96,96,96,96,96,96,96,96,96,96,96,96,96,96,40,96,96,96,96,96,96,96,96,96,96,96,96,96,96,224,4,4,4,4,4,4,4,4,4,4,96,96,96,96,96,96,
    96,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,96,96,96,96,96,96,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,96,96,96,96,96 };
HALO_INLINE void encode_piece_fast(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *bytes, uint32_t len) {
    if (len <= 2u) { if (len == 1u) { sc->ids[sc->used++] = bpe->byte_id[bytes[0]]; return; }
        if (len == 2u && ((bytes[0] | bytes[1]) & 0x80u) == 0u) { int32_t m = bpe->ascii_pair_id[((uint32_t)bytes[0] << 7) | bytes[1]];
            if (m >= 0) sc->ids[sc->used++] = m; else { sc->ids[sc->used++] = bpe->byte_id[bytes[0]]; sc->ids[sc->used++] = bpe->byte_id[bytes[1]]; } return; }
        if (len == 0u) return; }
    uint32_t h32 = halo_hash_bytes(bytes, len); WordCacheL1Slot *l1 = (len <= L1_WCACHE_MAX_B) ? &sc->wcache_l1[h32 & (L1_WCACHE_SLOTS - 1u)] : NULL;
    if (l1 && l1->hash32 == h32 && l1->byte_len == len && halo_bytes_eq(l1->bytes, bytes, len)) {
        memcpy(sc->ids + sc->used, l1->ids, 3u * sizeof(int32_t)); sc->used += l1->n_ids; return; }
    if (bpe->ignore_merges && len <= bpe->max_vocab_len) { int32_t wid = vocab_lookup(bpe, h32, bytes, len);
        if (wid >= 0 && !(wid < bpe->special_cap && bpe->is_special_id[wid])) { sc->ids[sc->used++] = wid;
            if (l1) { l1->hash32 = h32; l1->byte_len = (uint8_t)len; l1->n_ids = 1u; memcpy(l1->bytes, bytes, len); l1->ids[0] = wid; }
            return; } }
    WordCacheL2Slot *l2_set = (len <= L2_WCACHE_MAX_B) ? &sc->wcache_l2[((h32 >> 13) & (L2_WCACHE_SETS - 1u)) * 2u] : NULL;
    if (l2_set) for (int w = 0; w < 2; w++) { const WordCacheL2Slot *s = &l2_set[w];
        if (s->hash32 == h32 && s->byte_len == len && halo_bytes_eq(s->bytes, bytes, len)) {
            memcpy(sc->ids + sc->used, s->ids, (size_t)s->n_ids * sizeof(int32_t)); sc->used += s->n_ids; return; } }
    halo_encode_bpe_miss(bpe, sc, bytes, len, h32, l1, l2_set); }
void halo_pretokenize_ascii_segment(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t seg_len);
void halo_dispatch_mixed_segment(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t len, uint32_t first_na);
void halo_encode_full_document(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *txt, uint32_t len, int append_eos, int32_t eos_id, int truncate_len);
HALO_EXPORT void halo_free_token_slabs(void *slabs_ptr);
#endif
"""

_C_RUNTIME_UNIT = r"""
#include "halo_native.h"
#include <sys/mman.h>
void *halo_aligned_alloc64(size_t size) { void *ptr = NULL; size_t actual = size ? size : 64;
    if (posix_memalign(&ptr, 64, actual) != 0) return NULL;
#ifdef MADV_HUGEPAGE
    uintptr_t a = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u, b = ((uintptr_t)ptr + actual) & ~(uintptr_t)4095u;
    if (actual >= (2u << 20) && b > a) madvise((void *)a, (size_t)(b - a), MADV_HUGEPAGE);
#endif
    return ptr; }
HALO_EXPORT void halo_free(void *ptr) { free(ptr); }
HALO_EXPORT void halo_free_token_slabs(void *slabs_ptr) { TokenSlabs *s = (TokenSlabs *)slabs_ptr; if (!s) return;
    for (int32_t i = 0; i < s->n_slices; i++) free(s->slice_vals[i]);
    free(s->slice_vals); free((void *)s->doc_ptrs); free(s->doc_lens); free(s); }
"""

_VP, _I32, _I64, _INT, _CP = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int, ctypes.c_char_p
_PVP, _PI64 = ctypes.POINTER(_VP), ctypes.POINTER(_I64)
_P4 = [_VP, _VP, _VP, _VP, _PI64, _PVP, _PI64]
_S1 = {"halo_free": ([_VP], None), "halo_free_token_slabs": ([_VP], None), "halo_set_unicode_cats": ([_CP], None)}
_S2 = {
    "halo_read_parquet_strings": ([_CP, _PI64, _PVP, _PI64], _INT),
    "halo_load_tekken_bpe": ([_CP, _INT, _CP, _I32, _INT], _VP),
}
_SIGNATURES = {**_S1, **_S2, "halo_encode_tekken": (_P4, _INT), "halo_pack_bfd": (_P4, _INT)}


class _CBufferOwner:
    """Zero-copy Arrow foreign-buffer lifetime holder freeing C heap memory on GC."""

    __slots__ = ("_free_fn", "_ptr")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr, self._free_fn = ptr, free_fn

    def __del__(self) -> None:
        if self._ptr:
            self._free_fn(ctypes.c_void_p(self._ptr))
            self._ptr = 0


def foreign_pa_buffer(ptr_val: int | None, nbytes: int, lib: ctypes.CDLL) -> pa.Buffer:
    """Wrap a 64-byte-aligned C allocation in a PyArrow zero-copy foreign buffer."""
    addr = int(ptr_val or 0)
    return pa.foreign_buffer(addr, nbytes, base=_CBufferOwner(addr, lib.halo_free))


def _cpu_compile_flags() -> tuple[list[str], list[str]]:
    no_uw = ("-fno-unwind-tables", "-fno-asynchronous-unwind-tables", "-fno-stack-protector", "-fno-math-errno")
    cflags, lflags = ["-pipe", *no_uw, "-fvisibility=hidden", "-pthread", "-fPIC"], ["-pthread", "-shared"]
    if platform.system() == "Linux":
        cflags.append("-fno-semantic-interposition")
        ld = "-fuse-ld=lld" if shutil.which("ld.lld") else ("-fuse-ld=gold" if shutil.which("ld.gold") else "")
        lflags += ([ld] if ld else []) + ["-Wl,-O0,--build-id=none,--hash-style=gnu"]
    if platform.machine() == "x86_64" and Path("/proc/cpuinfo").is_file():
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        cflags += (["-msse4.2"] if "sse4_2" in text else []) + (
            ["-mavx2", "-mbmi", "-mbmi2", "-mpopcnt"] if ("avx2" in text and "bmi2" in text) else []
        )
    return cflags, lflags


def _reap_pending_compile() -> None:
    for job in (_compile_state.pop("pending", None) or {}).values():
        with _proc_lock:
            job["aborted"], procs = True, list(job["procs"])
        for proc in procs:
            with contextlib.suppress(OSError):
                if proc.poll() is None:
                    proc.kill()
        if (thr := job.get("thread")) is not None:
            thr.join(timeout=5.0)
        for proc in job["procs"]:
            with contextlib.suppress(Exception):
                proc.communicate()
        shutil.rmtree(job["bdir"], ignore_errors=True)


atexit.register(_reap_pending_compile)


def _wait_proc(proc: subprocess.Popen[bytes], job: dict[str, Any]) -> int:
    _, err_b = proc.communicate()
    if proc.returncode != 0 and not job["failed"]:
        job["failed"] = err_b.decode("utf-8", errors="replace")
    return proc.returncode


def _run_compile_worker(job: dict[str, Any], cc: str, all_u: Sequence[tuple[str, str, str]]) -> None:
    bdir, cflags, lflags, so = job["bdir"], job["cflags"], job["lflags"], job["so"]
    lsets = (lflags, ["-pthread", "-shared"]) if any(f.startswith("-fuse-ld=") for f in lflags) else (lflags,)
    direct = len(all_u) == 1
    if direct:
        stem, src, opt = all_u[0]
        cp = bdir / f"{stem}.c"
        cp.write_text(src, encoding="utf-8")
        link_head, link_inputs = [cc, opt, *cflags, f"-I{bdir}"], [str(cp)]
    else:
        max_j = max(1, min(len(all_u), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))
        run, objs = [], []
        for stem, src, opt in all_u:
            cp, op = bdir / f"{stem}.c", bdir / f"{stem}.o"
            cp.write_text(src, encoding="utf-8")
            objs.append(str(op))
            while len(run) >= max_j:
                _wait_proc(run.pop(0), job)
            with _proc_lock:
                if job["aborted"]:
                    break
                p = subprocess.Popen(
                    [cc, opt, *cflags, f"-I{bdir}", "-c", str(cp), "-o", str(op)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                job["procs"].append(p)
                run.append(p)
        for done in run:
            _wait_proc(done, job)
        link_head, link_inputs = [cc], objs
    for lf in lsets if (not job["failed"] and not job["aborted"]) else ():
        with _proc_lock:
            if job["aborted"]:
                break
            lp = subprocess.Popen(
                [*link_head, *lf, *link_inputs, "-o", str(so)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            job["procs"].append(lp)
        _, lerr = lp.communicate()
        if lp.returncode == 0:
            job["failed"] = ""
            break
        job["failed"] = lerr.decode("utf-8", errors="replace")
    job["done_t"] = time.perf_counter()


def _spawn_compile_job(
    units: Sequence[tuple[str, str, str]], key: str, *, include_rt: bool = True
) -> dict[str, Any] | None:
    if not (cc := shutil.which("gcc") or shutil.which("cc")):
        _compile_state["disabled"] = True
        return None
    t0, bdir = time.perf_counter(), Path(tempfile.mkdtemp(prefix=f"halo-{key}-"))
    if include_rt:
        (bdir / "halo_native.h").write_text(C_NATIVE_HEADER, encoding="utf-8")
    cflags, lflags = _cpu_compile_flags()
    all_u = (("rt_init", _C_RUNTIME_UNIT, "-O1"), *units) if include_rt else tuple(units)
    job = {"key": key, "bdir": bdir, "so": bdir / f"halo_{key}.so", "cflags": cflags, "lflags": lflags, "procs": []}
    job.update(failed="", aborted=False, t0=t0, done_t=t0, n_units=len(all_u))
    job["thread"] = thr = threading.Thread(target=_run_compile_worker, args=(job, cc, all_u), daemon=True)
    thr.start()
    return job


def _finish_compile_job(job: dict[str, Any]) -> ctypes.CDLL | None:
    wait_t0 = time.perf_counter()
    job["thread"].join()
    bdir, so, key = job["bdir"], job["so"], job["key"]
    if job["failed"] or not so.is_file():
        logger.debug("Native C99 build (%s) failed: %s", key, job["failed"])
        shutil.rmtree(bdir, ignore_errors=True)
        return None
    lib = ctypes.CDLL(str(so))
    shutil.rmtree(bdir, ignore_errors=True)
    for sym, (argtypes, restype) in _SIGNATURES.items():
        if (fn := getattr(lib, sym, None)) is not None:
            fn.argtypes, fn.restype = argtypes, restype
    if (set_cats := getattr(lib, "halo_set_unicode_cats", None)) is not None:
        cats_bytes = tekken_unicode_categories()
        set_cats(cats_bytes)
        _compile_state.setdefault("cats_refs", []).append(cats_bytes)
    _compile_state.setdefault("libs", []).append(lib)
    now = time.perf_counter()
    wall_ms = round((max(job["done_t"], job["t0"]) - job["t0"]) * 1000.0, 2)
    wait_ms = round((now - wait_t0) * 1000.0, 2)
    _compile_state["compile_wall_ms"] = max(float(_compile_state.get("compile_wall_ms", 0.0)), wall_ms)
    _compile_state["compile_wait_ms"] = round(float(_compile_state.get("compile_wait_ms", 0.0)) + wait_ms, 2)
    _compile_state[f"{key}_wall_ms"] = wall_ms
    _compile_state["units_compiled"] = int(_compile_state.get("units_compiled", 0)) + int(job["n_units"])
    return lib


def start_async_c_compile(
    units: Sequence[tuple[str, str, str]], syms: Sequence[str], *, key: str = "all", include_rt: bool = True
) -> None:
    """Start background parallel C99 compile + link when no loaded library or pending job covers ``syms``."""
    pending: dict[str, dict[str, Any]] = _compile_state.setdefault("pending", {})
    libs: list[ctypes.CDLL] = _compile_state.get("libs", [])
    if _compile_state.get("disabled") or key in pending or all(any(hasattr(lb, s) for lb in libs) for s in syms):
        return
    if (job := _spawn_compile_job(units, key, include_rt=include_rt)) is not None:
        pending[key] = job


def ensure_no_pending_compile() -> None:
    """Finish all in-flight async C99 compiles before returning so zero child processes survive."""
    pending: dict[str, dict[str, Any]] = _compile_state.get("pending") or {}
    while pending:
        _finish_compile_job(pending.popitem()[1])


def _find_sym(sym: str) -> ctypes.CDLL | None:
    return next((lb for lb in _compile_state.get("libs", []) if hasattr(lb, sym)), None)


def has_loaded_c_lib(required_symbol: str) -> bool:
    """Return True if an already-compiled library in this process exports ``required_symbol``."""
    return _find_sym(required_symbol) is not None


def load_compiled_c_lib(
    units: Sequence[tuple[str, str, str]], sym: str, *, key: str = "all", include_rt: bool = True
) -> ctypes.CDLL | None:
    """Return a loaded C99 library exporting ``sym``, joining any matching pending build first."""
    if _compile_state.get("disabled"):
        return None
    if (hit := _find_sym(sym)) is not None:
        return hit
    pending = _compile_state.get("pending") or {}
    cands = (key, "bpe", "all") if key == "bfd" else ((key, "all") if key != "all" else ("all",))
    for cand in cands:
        if (job := pending.pop(cand, None)) is not None and _finish_compile_job(job) and (hit := _find_sym(sym)):
            return hit
    if (job := _spawn_compile_job(units, key, include_rt=include_rt)) is None or (
        lib := _finish_compile_job(job)
    ) is None:
        _compile_state["disabled"] = True
        return None
    return lib if hasattr(lib, sym) else None


def last_native_compile_ms() -> dict[str, float | int]:
    """Return measured cold C99 compile telemetry for the current process."""
    w, wt = float(_compile_state.get("compile_wall_ms", 0.0)), float(_compile_state.get("compile_wait_ms", 0.0))
    return {
        "compile_wall_ms": w,
        "compile_wait_ms": wt,
        "units_compiled": int(_compile_state.get("units_compiled", 0)),
    }
