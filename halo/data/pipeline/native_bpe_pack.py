"""C99 64-ary TZCNT Best-Fit-Decreasing sequence packer and native C99 pipeline preloader."""

from __future__ import annotations

import ctypes
import functools
import logging
from collections.abc import Callable
from typing import Any

import pyarrow as pa

from halo.data.pipeline.native_compile import (
    ensure_no_pending_compile,
    foreign_pa_buffer,
    has_loaded_c_lib,
    load_compiled_c_lib,
    start_async_c_compile,
)
from halo.data.pipeline.parquet_snappy import PARQUET_C_UNITS
from halo.data.pipeline.tekken_bpe import TEKKEN_C_UNITS, NativeTokenSlabs

logger = logging.getLogger(__name__)

_C_PACK_BFD = r"""
#include "halo_native.h"
#include <pthread.h>
#define BFD_MAX_SEQ 262144
typedef struct { int32_t num_bins, total_items, out_bin_base, out_item_base; int64_t total_tokens, out_tok_base, *ordered_flat_src;
    int32_t *bin_tok_lens, *bin_item_cnts, *ordered_doc, *ordered_suboff, *ordered_item_len; } BfdBatchResult;
typedef struct { const int32_t *in_offs32; const int64_t *in_offs64; const void *in_vals, *in_vals2;
    const int32_t *const *slab_ptrs; const uint32_t *slab_lens; int in_offs_large, val_bytes, val2_bytes, overflow_split;
    int32_t num_docs, batch_rows, seq_length, num_batches, next_batch, *out_seq_lens;
    BfdBatchResult *batches; void *out_vals, *out_vals2; } BfdJob;
HALO_INLINE void bitset_add(uint64_t *top, uint64_t *mid, uint64_t *leaf, int32_t space) {
    uint32_t s = (uint32_t)(space - 1), g2 = s >> 6, b2 = s & 63u, g1 = s >> 12, b1 = g2 & 63u;
    leaf[g2] |= 1ull << b2; mid[g1] |= 1ull << b1; *top |= 1ull << g1; }
HALO_INLINE void bitset_rem(uint64_t *top, uint64_t *mid, uint64_t *leaf, int32_t space) {
    uint32_t s = (uint32_t)(space - 1), g2 = s >> 6, b2 = s & 63u, g1 = s >> 12, b1 = g2 & 63u; leaf[g2] &= ~(1ull << b2);
    if (leaf[g2] == 0 && (mid[g1] &= ~(1ull << b1)) == 0) *top &= ~(1ull << g1); }
HALO_INLINE int32_t bitset_search(uint64_t top, const uint64_t *mid, const uint64_t *leaf, int32_t length) {
    uint32_t q = (uint32_t)(length - 1), g2 = q >> 6, b2 = q & 63u; uint64_t m2 = leaf[g2] & (~0ull << b2);
    if (m2) return (int32_t)((g2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u); uint32_t g1 = q >> 12, b1 = (g2 & 63u) + 1u;
    uint64_t m1 = (b1 < 64u) ? (mid[g1] & (~0ull << b1)) : 0ull;
    if (m1) { uint32_t ng2 = (g1 << 6) + (uint32_t)__builtin_ctzll(m1); return (int32_t)((ng2 << 6) + (uint32_t)__builtin_ctzll(leaf[ng2]) + 1u); }
    uint32_t ng1 = (uint32_t)__builtin_ctzll(top & (~0ull << (g1 + 1u))), ng2 = (ng1 << 6) + (uint32_t)__builtin_ctzll(mid[ng1]);
    return (int32_t)((ng2 << 6) + (uint32_t)__builtin_ctzll(leaf[ng2]) + 1u); }
static void *bfd_pass1_worker(void *arg) { BfdJob *job = (BfdJob *)arg;
    int32_t seq_len = job->seq_length, cap_items = job->batch_rows * 2 + 64;
    uint32_t n_leaf = ((uint32_t)seq_len + 63u) >> 6, n_mid = (n_leaf + 63u) >> 6;
    uint64_t *leaf = (uint64_t *)malloc(n_leaf * 8u), *mid = (uint64_t *)malloc(n_mid * 8u);
    int32_t *fifo_head = (int32_t *)malloc((size_t)(seq_len + 1) * 4u), *fifo_tail = (int32_t *)malloc((size_t)(seq_len + 1) * 4u), *counts = (int32_t *)malloc((size_t)(seq_len + 1) * 4u);
    int64_t *item_flat = (int64_t *)malloc((size_t)cap_items * 8u);
    int32_t *item_doc = (int32_t *)malloc((size_t)cap_items * 4u), *item_sub = (int32_t *)malloc((size_t)cap_items * 4u), *item_len = (int32_t *)malloc((size_t)cap_items * 4u);
    int32_t *sorted_idx = (int32_t *)malloc((size_t)cap_items * 4u), *item_next = (int32_t *)malloc((size_t)cap_items * 4u), *bin_next = (int32_t *)malloc((size_t)cap_items * 4u);
    int32_t *bin_head = (int32_t *)malloc((size_t)cap_items * 4u), *bin_tail = (int32_t *)malloc((size_t)cap_items * 4u);
    for (;;) { int32_t b = __atomic_fetch_add(&job->next_batch, 1, __ATOMIC_RELAXED); if (b >= job->num_batches) break;
        int32_t d_start = b * job->batch_rows, d_end = d_start + job->batch_rows > job->num_docs ? job->num_docs : d_start + job->batch_rows, K = 0;
        for (int32_t d = d_start; d < d_end; d++) {
            int64_t s0 = job->slab_lens ? 0 : (job->in_offs_large ? job->in_offs64[d] : (int64_t)job->in_offs32[d]);
            int64_t len = job->slab_lens ? (int64_t)job->slab_lens[d] : ((job->in_offs_large ? job->in_offs64[d + 1] : (int64_t)job->in_offs32[d + 1]) - s0);
            if (len > 0) K += job->overflow_split ? (int32_t)((len + seq_len - 1) / seq_len) : 1; }
        BfdBatchResult *res = &job->batches[b]; if (K == 0) { memset(res, 0, sizeof(*res)); continue; } if (K > cap_items) {
            cap_items = K * 2; item_flat = (int64_t *)realloc(item_flat, (size_t)cap_items * 8u);
            item_doc = (int32_t *)realloc(item_doc, (size_t)cap_items * 4u); item_sub = (int32_t *)realloc(item_sub, (size_t)cap_items * 4u);
            item_len = (int32_t *)realloc(item_len, (size_t)cap_items * 4u); sorted_idx = (int32_t *)realloc(sorted_idx, (size_t)cap_items * 4u);
            item_next = (int32_t *)realloc(item_next, (size_t)cap_items * 4u); bin_next = (int32_t *)realloc(bin_next, (size_t)cap_items * 4u);
            bin_head = (int32_t *)realloc(bin_head, (size_t)cap_items * 4u); bin_tail = (int32_t *)realloc(bin_tail, (size_t)cap_items * 4u);
        } int32_t cur = 0; for (int32_t d = d_start; d < d_end; d++) {
            int64_t s0 = job->slab_lens ? 0 : (job->in_offs_large ? job->in_offs64[d] : (int64_t)job->in_offs32[d]);
            int64_t len = job->slab_lens ? (int64_t)job->slab_lens[d] : ((job->in_offs_large ? job->in_offs64[d + 1] : (int64_t)job->in_offs32[d + 1]) - s0);
            if (len <= 0) continue; if (!job->overflow_split) {
                item_flat[cur] = s0; item_doc[cur] = d; item_sub[cur] = 0; item_len[cur++] = (len > seq_len) ? seq_len : (int32_t)len;
            } else { for (int32_t sub = 0; len > 0; sub += seq_len, len -= seq_len) {
                    int32_t piece = (len > seq_len) ? seq_len : (int32_t)len;
                    item_flat[cur] = s0 + sub; item_doc[cur] = d; item_sub[cur] = sub; item_len[cur++] = piece; } } }
        memset(counts, 0, (size_t)(seq_len + 1) * 4u); for (int32_t i = 0; i < K; i++) counts[item_len[i]]++;
        for (int32_t L = seq_len, acc = 0; L >= 1; L--) { int32_t c = counts[L]; counts[L] = acc; acc += c; }
        for (int32_t i = 0; i < K; i++) sorted_idx[counts[item_len[i]]++] = i;
        uint64_t top = 0; memset(mid, 0, n_mid * 8u); memset(leaf, 0, n_leaf * 8u);
        for (int32_t s = 0; s <= seq_len; s++) fifo_head[s] = fifo_tail[s] = -1; bitset_add(&top, mid, leaf, seq_len);
        int32_t num_bins = 0;
        res->bin_tok_lens = (int32_t *)malloc((size_t)K * 4u); res->bin_item_cnts = (int32_t *)malloc((size_t)K * 4u);
        for (int32_t si = 0; si < K; si++) {
            int32_t idx = sorted_idx[si], length = item_len[idx], space = bitset_search(top, mid, leaf, length), bin_id;
            if (space < seq_len) { bin_id = fifo_head[space];
                if ((fifo_head[space] = bin_next[bin_id]) < 0) { fifo_tail[space] = -1; bitset_rem(&top, mid, leaf, space); }
            } else {
                bin_id = num_bins++; bin_head[bin_id] = bin_tail[bin_id] = -1; res->bin_tok_lens[bin_id] = res->bin_item_cnts[bin_id] = 0;
            } item_next[idx] = -1;
            if (bin_tail[bin_id] < 0) bin_head[bin_id] = bin_tail[bin_id] = idx; else { item_next[bin_tail[bin_id]] = idx; bin_tail[bin_id] = idx; }
            res->bin_tok_lens[bin_id] += length; res->bin_item_cnts[bin_id] += 1; int32_t ns = space - length; if (ns > 0) {
                bin_next[bin_id] = -1;
                if (fifo_tail[ns] < 0) { fifo_head[ns] = fifo_tail[ns] = bin_id; bitset_add(&top, mid, leaf, ns); }
                else { bin_next[fifo_tail[ns]] = bin_id; fifo_tail[ns] = bin_id; } } }
        res->num_bins = num_bins; res->total_items = K; res->ordered_item_len = (int32_t *)malloc((size_t)K * 4u);
        if (job->slab_ptrs) { res->ordered_doc = (int32_t *)malloc((size_t)K * 4u); res->ordered_suboff = (int32_t *)malloc((size_t)K * 4u); }
        else res->ordered_flat_src = (int64_t *)malloc((size_t)K * 8u); int32_t out_i = 0; int64_t tot_tok = 0;
        for (int32_t bi = 0; bi < num_bins; bi++) { tot_tok += res->bin_tok_lens[bi];
            for (int32_t it = bin_head[bi]; it >= 0; it = item_next[it]) {
                if (job->slab_ptrs) { res->ordered_doc[out_i] = item_doc[it]; res->ordered_suboff[out_i] = item_sub[it]; }
                else res->ordered_flat_src[out_i] = item_flat[it]; res->ordered_item_len[out_i++] = item_len[it]; } }
        res->total_tokens = tot_tok; } free(leaf); free(mid); free(fifo_head); free(fifo_tail); free(counts);
    free(item_flat); free(item_doc); free(item_sub); free(item_len); free(sorted_idx); free(item_next); free(bin_next); free(bin_head); free(bin_tail);
    return NULL; }
static void *bfd_pass2_worker(void *arg) { BfdJob *job = (BfdJob *)arg;
    const uint8_t *src1 = (const uint8_t *)job->in_vals, *src2 = (const uint8_t *)job->in_vals2;
    uint8_t *dst1 = (uint8_t *)job->out_vals, *dst2 = (uint8_t *)job->out_vals2;
    size_t vb1 = (size_t)job->val_bytes, vb2 = (size_t)job->val2_bytes; for (;;) {
        int32_t b = __atomic_fetch_add(&job->next_batch, 1, __ATOMIC_RELAXED); if (b >= job->num_batches) break;
        const BfdBatchResult *res = &job->batches[b]; if (res->num_bins == 0) continue;
        size_t cur_tok = (size_t)res->out_tok_base; for (int32_t i = 0; i < res->total_items; i++) {
            int32_t plen = res->ordered_item_len[i];
            if (job->slab_ptrs) memcpy((int32_t *)dst1 + cur_tok, job->slab_ptrs[res->ordered_doc[i]] + res->ordered_suboff[i], (size_t)plen * 4u);
            else { size_t s0 = (size_t)res->ordered_flat_src[i]; memcpy(dst1 + cur_tok * vb1, src1 + s0 * vb1, (size_t)plen * vb1);
                if (src2 && dst2) memcpy(dst2 + cur_tok * vb2, src2 + s0 * vb2, (size_t)plen * vb2); }
            job->out_seq_lens[res->out_item_base + i] = plen; cur_tok += (size_t)plen; } } return NULL; }
HALO_EXPORT int halo_pack_bfd(const void *in_offsets, const void *in_vals, const void *in_vals2, void *slabs_ptr, const int64_t *params, void **out_ptrs, int64_t *out_meta) {
    int in_offs_large = (int)params[0], val_bytes = (int)params[1], val2_bytes = (int)params[2], overflow_split = (int)params[6], num_threads = (int)params[7];
    int32_t num_docs = (int32_t)params[3], batch_rows = (int32_t)params[4], seq_length = (int32_t)params[5];
    TokenSlabs *slabs = (TokenSlabs *)slabs_ptr; BfdJob job; memset(&job, 0, sizeof(job));
    if (slabs) { job.slab_ptrs = slabs->doc_ptrs; job.slab_lens = slabs->doc_lens; job.val_bytes = 4; job.num_docs = slabs->kept_rows; }
    else { if (in_offs_large) job.in_offs64 = (const int64_t *)in_offsets; else job.in_offs32 = (const int32_t *)in_offsets;
        job.in_offs_large = in_offs_large; job.in_vals = in_vals; job.in_vals2 = in_vals2;
        job.val_bytes = val_bytes; job.val2_bytes = val2_bytes; job.num_docs = num_docs; }
    job.batch_rows = batch_rows; job.seq_length = seq_length; job.overflow_split = overflow_split;
    if (job.seq_length < 1 || job.seq_length > BFD_MAX_SEQ || job.batch_rows < 1 || job.num_docs < 0) { if (slabs) halo_free_token_slabs(slabs); return -1; }
    int32_t nb = (job.num_docs + job.batch_rows - 1) / job.batch_rows;
    int nt = num_threads < 1 ? 1 : (num_threads > 64 ? 64 : num_threads); if (nb > 0 && nt > nb) nt = nb;
    job.num_batches = nb; job.batches = (BfdBatchResult *)calloc((size_t)(nb + 1), sizeof(BfdBatchResult)); pthread_t tids[64];
    for (int t = 1; t < nt; t++) pthread_create(&tids[t], NULL, bfd_pass1_worker, &job); if (nb > 0) bfd_pass1_worker(&job);
    for (int t = 1; t < nt; t++) pthread_join(tids[t], NULL);
    int32_t total_bins = 0, total_items = 0, bc = 0, ic = 0; int64_t total_toks = 0, tc = 0; for (int32_t b = 0; b < nb; b++) {
        job.batches[b].out_bin_base = total_bins; job.batches[b].out_item_base = total_items; job.batches[b].out_tok_base = total_toks;
        total_bins += job.batches[b].num_bins; total_items += job.batches[b].total_items; total_toks += job.batches[b].total_tokens;
    } int vlarge = ((!slabs && in_offs_large) || total_toks > 0x7FFFFFFFll) ? 1 : 0;
    void *val_offs = halo_aligned_alloc64((size_t)(total_bins + 1) * (vlarge ? 8u : 4u));
    void *vals1 = halo_aligned_alloc64((size_t)total_toks * (size_t)job.val_bytes);
    void *vals2 = job.in_vals2 ? halo_aligned_alloc64((size_t)total_toks * (size_t)job.val2_bytes) : NULL;
    int32_t *seq_offs = (int32_t *)halo_aligned_alloc64((size_t)(total_bins + 1) * 4u);
    int32_t *seq_lens = (int32_t *)halo_aligned_alloc64((size_t)total_items * 4u); for (int32_t b = 0; b < nb; b++) {
        const BfdBatchResult *r = &job.batches[b]; for (int32_t bi = 0; bi < r->num_bins; bi++) {
            if (vlarge) ((int64_t *)val_offs)[bc] = tc; else ((int32_t *)val_offs)[bc] = (int32_t)tc;
            seq_offs[bc++] = ic; tc += r->bin_tok_lens[bi]; ic += r->bin_item_cnts[bi]; } }
    if (vlarge) ((int64_t *)val_offs)[bc] = tc; else ((int32_t *)val_offs)[bc] = (int32_t)tc; seq_offs[bc] = ic;
    job.out_vals = vals1; job.out_vals2 = vals2; job.out_seq_lens = seq_lens; job.next_batch = 0;
    for (int t = 1; t < nt; t++) pthread_create(&tids[t], NULL, bfd_pass2_worker, &job); if (nb > 0) bfd_pass2_worker(&job);
    for (int t = 1; t < nt; t++) pthread_join(tids[t], NULL); for (int32_t b = 0; b < nb; b++) {
        free(job.batches[b].bin_tok_lens); free(job.batches[b].bin_item_cnts); free(job.batches[b].ordered_doc);
        free(job.batches[b].ordered_suboff); free(job.batches[b].ordered_flat_src); free(job.batches[b].ordered_item_len); }
    free(job.batches); if (slabs) halo_free_token_slabs(slabs);
    out_ptrs[0] = val_offs; out_ptrs[1] = vals1; out_ptrs[2] = vals2; out_ptrs[3] = seq_offs; out_ptrs[4] = seq_lens;
    out_meta[0] = total_bins; out_meta[1] = total_toks; out_meta[2] = total_items; out_meta[3] = vlarge; return 0; }
"""

BFD_C_UNITS: tuple[tuple[str, str, str], ...] = (("bfd_pack", _C_PACK_BFD, "-O2"),)


def preload_native_pipeline(*, include_bfd: bool) -> None:
    """Start split async C99 compiles: 1-TU direct halo_pq.so overlapped with parallel halo_bpe.so."""
    start_async_c_compile(PARQUET_C_UNITS, ("halo_read_parquet_strings",), key="pq", include_rt=False)
    bpe_units = (*TEKKEN_C_UNITS, *(BFD_C_UNITS if include_bfd else ()))
    bpe_syms = ("halo_encode_tekken", *(("halo_pack_bfd",) if include_bfd else ()))
    start_async_c_compile(bpe_units, bpe_syms, key="bpe")


def finish_pending_native_compile() -> None:
    """Ensure any asynchronous C99 compile job has exited cleanly before the measured stage completes."""
    ensure_no_pending_compile()


def reap_pending_native_compile[FnT: Callable[..., Any]](fn: FnT) -> FnT:
    """Decorator guaranteeing any async C99 compile exits before ``fn`` returns or raises."""

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        finally:
            ensure_no_pending_compile()

    return _wrapped  # type: ignore[return-value]


def load_native_lib(*, include_bfd: bool = True) -> ctypes.CDLL | None:
    """Synchronously compile and load the split native C99 pipeline libraries."""
    load_compiled_c_lib(PARQUET_C_UNITS, "halo_read_parquet_strings", key="pq", include_rt=False)
    bpe_units = (*TEKKEN_C_UNITS, *(BFD_C_UNITS if include_bfd else ()))
    return load_compiled_c_lib(bpe_units, "halo_pack_bfd" if include_bfd else "halo_encode_tekken", key="bpe")


def _extract_flat_int_list_column(col: pa.ChunkedArray) -> tuple[pa.Array, pa.Array, int, bool] | None:
    arr = col.combine_chunks()
    is_list = pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)
    if arr.null_count > 0 or not is_list or arr.values.null_count > 0:
        return None
    vt = arr.type.value_type
    return (
        (arr.offsets, arr.values, 4 if vt == pa.int32() else 8, pa.types.is_large_list(arr.type))
        if vt in (pa.int32(), pa.int64())
        else None
    )


def _wrap_bfd_table(
    lib: ctypes.CDLL, names: list[str], cols_spec: list[tuple[pa.DataType, int]], ptrs: Any, meta: Any
) -> pa.Table | None:
    nbins, ntoks, nitems, large = int(meta[0]), int(meta[1]), int(meta[2]), bool(meta[3])
    vo_buf = foreign_pa_buffer(ptrs[0], (nbins + 1) * (8 if large else 4), lib)
    vo_arr = pa.Array.from_buffers(pa.int64() if large else pa.int32(), nbins + 1, [None, vo_buf])
    lcls = pa.LargeListArray if large else pa.ListArray
    cols = [
        lcls.from_arrays(
            vo_arr, pa.Array.from_buffers(vt, ntoks, [None, foreign_pa_buffer(ptrs[i + 1], ntoks * vb, lib)])
        )
        for i, (vt, vb) in enumerate(cols_spec)
    ]
    so_pa, sl_pa = foreign_pa_buffer(ptrs[3], (nbins + 1) * 4, lib), foreign_pa_buffer(ptrs[4], nitems * 4, lib)
    if nbins == 0:
        return None
    so_arr = pa.Array.from_buffers(pa.int32(), nbins + 1, [None, so_pa])
    cols.append(pa.ListArray.from_arrays(so_arr, pa.Array.from_buffers(pa.int32(), nitems, [None, sl_pa])))
    return pa.Table.from_arrays(cols, names=[*names, "seq_lengths"])


def pack_bfd_table_fast(table: pa.Table, seq_length: int, **kw: Any) -> pa.Table | None:
    """Pack a 1- or 2-column integer-list Arrow Table in 1,000-row batches via C99 64-ary TZCNT BFD."""
    if not (1 <= seq_length <= 262144) or table.num_columns not in (1, 2):
        return None
    if table.num_rows < 256 and not has_loaded_c_lib("halo_pack_bfd"):
        return None
    col0 = _extract_flat_int_list_column(table.column(0))
    lib = load_compiled_c_lib(BFD_C_UNITS, "halo_pack_bfd", key="bfd") if col0 is not None else None
    if lib is None or col0 is None:
        return None
    offs0, vals0, vb0, large0 = col0
    cspec, vals1, vb1 = [(table.column(0).type.value_type, vb0)], None, 0
    if table.num_columns == 2:
        col1 = _extract_flat_int_list_column(table.column(1))
        if col1 is None or col1[3] != large0 or not offs0.equals(col1[0]):
            return None
        _, vals1, vb1, _ = col1
        cspec.append((table.column(1).type.value_type, vb1))
    if log_label := kw.get("log_label"):
        logger.info(f"{log_label}...")
    offs_p = ctypes.c_void_p(int(offs0.buffers()[1].address) + offs0.offset * (8 if large0 else 4))
    v0_b, v1_b = vals0.buffers()[1], (vals1.buffers()[1] if vals1 is not None else None)
    v0_p = ctypes.c_void_p(int(v0_b.address) + vals0.offset * vb0 if (len(vals0) > 0 and v0_b is not None) else 0)
    v1_p = ctypes.c_void_p(
        int(v1_b.address) + vals1.offset * vb1 if (vals1 is not None and len(vals1) > 0 and v1_b is not None) else 0
    )
    nb, lg = len(offs0) - 1, int(large0)
    p = (ctypes.c_int64 * 8)(
        lg, vb0, vb1, nb, kw["batch_rows"], seq_length, int(kw["overflow_split"]), max(1, kw["num_threads"])
    )
    ptrs, meta = (ctypes.c_void_p * 5)(), (ctypes.c_int64 * 4)()
    rc = lib.halo_pack_bfd(offs_p, v0_p, v1_p if table.num_columns == 2 else None, None, p, ptrs, meta)
    out = None if rc != 0 else _wrap_bfd_table(lib, table.column_names, cspec, ptrs, meta)
    if out is not None and log_label:
        logger.info(f"{log_label} completed")
    return out


def pack_bfd_slabs_fast(slabs: NativeTokenSlabs, seq_length: int, **kw: Any) -> pa.Table | None:
    """Pack directly from per-thread C99 token slabs into packed Arrow arrays without intermediate gather."""
    if not (1 <= seq_length <= 262144):
        return None
    lib = load_compiled_c_lib(BFD_C_UNITS, "halo_pack_bfd", key="bfd")
    raw_ptr = slabs.take_ptr() if lib is not None else 0
    if lib is None or not raw_ptr:
        return None
    if log_label := kw.get("log_label"):
        logger.info(f"{log_label}...")
    p = (ctypes.c_int64 * 8)(
        0, 4, 0, 0, kw["batch_rows"], seq_length, int(kw["overflow_split"]), max(1, kw["num_threads"])
    )
    ptrs, meta = (ctypes.c_void_p * 5)(), (ctypes.c_int64 * 4)()
    rc = lib.halo_pack_bfd(None, None, None, ctypes.c_void_p(raw_ptr), p, ptrs, meta)
    out = None if rc != 0 else _wrap_bfd_table(lib, ["input_ids"], [(pa.int32(), 4)], ptrs, meta)
    if out is not None and log_label:
        logger.info(f"{log_label} completed")
    return out
