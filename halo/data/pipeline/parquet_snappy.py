"""Single-pass L2-cached Snappy Parquet string column reader into zero-copy Arrow buffers."""

from __future__ import annotations

import ctypes
import hashlib
import os

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.native_compile import foreign_pa_buffer, has_loaded_c_lib, load_compiled_c_lib

_C_PQ_SNAPPY = r"""
#include "halo_native.h"
int halo_snappy_decompress_lim(
    const uint8_t *src, size_t src_len, uint8_t *dst, size_t max_out, int exact_full, size_t *out_got ) {
    const uint8_t *p = src, *src_end = src + src_len; uint64_t ulen = 0;
    for (int shift = 0; p < src_end && shift < 64; shift += 7) { uint8_t b = *p++; ulen |= ((uint64_t)(b & 0x7Fu)) << shift;
        if (!(b & 0x80u)) goto varint_ok; } return -1; varint_ok: if (exact_full && ulen != max_out) return -1;
    size_t want = (ulen < max_out) ? (size_t)ulen : max_out; uint8_t *op = dst, *op_end = dst + want;
    while (p < src_end && op < op_end) { uint8_t tag = *p++, tt = tag & 0x03u; if (tt == 0) { uint32_t len = (tag >> 2) + 1u;
            if (len > 60u) { uint32_t eb = len - 60u; if ((size_t)(src_end - p) < eb) return -1; len = 0;
                for (uint32_t b = 0; b < eb; b++) len |= ((uint32_t)p[b]) << (b * 8u); len += 1u; p += eb; }
            if ((size_t)(src_end - p) < len || (exact_full && (size_t)(op_end - op) < len)) return -1;
            size_t take = ((size_t)(op_end - op) < len) ? (size_t)(op_end - op) : (size_t)len;
            if (exact_full && take <= 16u && (size_t)(op_end - op) >= 16u && (size_t)(src_end - p) >= 16u) memcpy(op, p, 16);
            else memcpy(op, p, take); p += len; op += take; } else { uint32_t len = 0, offset = 0; if (tt == 1) {
                if (p >= src_end) return -1;
                len = ((tag >> 2) & 0x07u) + 4u; offset = (((uint32_t)(tag & 0xE0u)) << 3) | (uint32_t)(*p++);
            } else if (tt == 2) { if ((size_t)(src_end - p) < 2u) return -1;
                len = (tag >> 2) + 1u; offset = (uint32_t)p[0] | (((uint32_t)p[1]) << 8); p += 2; } else {
                if ((size_t)(src_end - p) < 4u) return -1; len = (tag >> 2) + 1u; memcpy(&offset, p, 4); p += 4; }
            if (offset == 0u || (size_t)(op - dst) < offset || (exact_full && (size_t)(op_end - op) < len)) return -1;
            size_t take = ((size_t)(op_end - op) < len) ? (size_t)(op_end - op) : (size_t)len;
            const uint8_t *match = op - offset;
            if (exact_full && offset >= 16u && (size_t)(op_end - op) >= take + 16u) {
                memcpy(op, match, 16);
                if (__builtin_expect(take > 16u, 0)) { uint8_t *lim = op + take; op += 16; match += 16;
                    do { memcpy(op, match, 16); op += 16; match += 16; } while (op < lim); op = lim;
                } else op += take;
            } else if (offset >= take) { memcpy(op, match, take); op += take; }
            else { for (size_t i = 0; i < take; i++) op[i] = match[i]; op += take; } } }
    if (op != op_end || (exact_full && p != src_end)) return -1; if (out_got) *out_got = want; return 0; }
HALO_INLINE void set_row_off(ParquetJob *job, int32_t row, size_t off) {
    if (job->is_large) job->offs64[row] = (int64_t)off; else job->offs32[row] = (int32_t)off; }
void *halo_parquet_decode_worker(void *arg) { ParquetJob *job = (ParquetJob *)arg;
    size_t scratch_cap = 512u * 1024u; uint8_t *scratch = (uint8_t *)malloc(scratch_cap);
    if (!scratch) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); return NULL; }
    while (!__atomic_load_n(&job->err_flag, __ATOMIC_RELAXED)) {
        int32_t idx = __atomic_fetch_add(&job->next_page, 1, __ATOMIC_RELAXED); if (idx >= job->num_pages) break;
        const DataPageTask *pg = &job->pages[idx]; if (pg->num_values == 0) continue; size_t cur_off = pg->dst_byte_off;
        uint8_t *dst = job->out_data + cur_off; if (pg->encoding == 0) { const uint8_t *ubuf = pg->comp_ptr;
            if (job->is_snappy) { if ((size_t)pg->uncomp_size > scratch_cap) { size_t ncap = (size_t)pg->uncomp_size + 65536u;
                    uint8_t *ns = (uint8_t *)realloc(scratch, ncap);
                    if (!ns) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; } scratch = ns; scratch_cap = ncap; }
                if (halo_snappy_decompress_lim(pg->comp_ptr, (size_t)pg->comp_size, scratch, (size_t)pg->uncomp_size, 1, NULL) != 0) {
                    __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; } ubuf = scratch; }
            const uint8_t *q = ubuf + pg->plain_skip, *q_end = ubuf + pg->uncomp_size;
            for (int32_t j = 0; j < pg->num_values; j++) { uint32_t slen = 0;
                if ((size_t)(q_end - q) < 4u) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
                memcpy(&slen, q, 4); q += 4;
                if ((size_t)(q_end - q) < slen) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
                set_row_off(job, pg->row_start + j, cur_off); if (slen > 0u) memcpy(dst, q, slen);
                dst += slen; q += slen; cur_off += slen; }
            if (q != q_end || cur_off != pg->dst_byte_off + pg->str_bytes) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
        } else { for (int32_t j = 0; j < pg->num_values; j++) { uint32_t did = pg->dict_idx[j], slen = job->dict_lens[did];
                set_row_off(job, pg->row_start + j, cur_off); if (slen > 0u) memcpy(dst, job->dict_ptrs[did], slen);
                dst += slen; cur_off += slen; } } } free(scratch); return NULL; }
"""

_C_PQ_READER = r"""
#include "halo_native.h"
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
HALO_INLINE int read_uvarint64(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp; uint64_t val = 0; for (int shift = 0; p < end && shift < 64; shift += 7) {
        uint8_t b = *p++; val |= ((uint64_t)(b & 0x7Fu)) << shift; if (!(b & 0x80u)) { *pp = p; *out = val; return 0; } }
    return -1; }
HALO_INLINE int64_t zigzag_decode64(uint64_t n) { return (int64_t)((n >> 1) ^ (~(n & 1ull) + 1ull)); }
static int skip_compact_value(const uint8_t **pp, const uint8_t *end, uint8_t type, int depth) {
    if (depth > 16 || *pp > end) return -1; uint64_t u = 0; switch (type) { case 1: case 2: return 0;
        case 3: if (*pp >= end) return -1; (*pp)++; return 0; case 4: case 5: case 6: return read_uvarint64(pp, end, &u);
        case 7: if ((size_t)(end - *pp) < 8) return -1; *pp += 8; return 0;
        case 8: if (read_uvarint64(pp, end, &u) != 0 || (uint64_t)(end - *pp) < u) return -1; *pp += u; return 0;
        case 9: case 10: { if (*pp >= end) return -1; uint8_t lh = *(*pp)++, et = lh & 0x0Fu; uint64_t cnt = lh >> 4;
            if (cnt == 15 && read_uvarint64(pp, end, &cnt) != 0) return -1;
            for (uint64_t i = 0; i < cnt; i++) if (skip_compact_value(pp, end, et, depth + 1) != 0) return -1; return 0; }
        case 11: { if (read_uvarint64(pp, end, &u) != 0) return -1; if (u == 0) return 0; if (*pp >= end) return -1;
            uint8_t kv = *(*pp)++; for (uint64_t i = 0; i < u; i++)
                if (skip_compact_value(pp, end, kv >> 4, depth + 1) != 0 || skip_compact_value(pp, end, kv & 0x0Fu, depth + 1) != 0) return -1;
            return 0; } case 12: { while (*pp < end) { uint8_t h = *(*pp)++; if (h == 0) return 0;
                if ((h >> 4) == 0 && read_uvarint64(pp, end, &u) != 0) return -1;
                if (skip_compact_value(pp, end, h & 0x0Fu, depth + 1) != 0) return -1; } return -1; } default: return -1; } }
typedef struct { int32_t page_type, uncomp_size, comp_size, num_values, encoding, def_encoding, rep_encoding; } ParsedPageHdr;
static int parse_page_header(const uint8_t **pp, const uint8_t *end, ParsedPageHdr *out) {
    memset(out, 0, sizeof(*out)); out->page_type = -1; int16_t prev_fid = 0; uint64_t u = 0; while (*pp < end) {
        uint8_t h = *(*pp)++; if (h == 0) return 0; uint8_t delta = h >> 4, ftype = h & 0x0Fu;
        if (!delta && read_uvarint64(pp, end, &u) != 0) return -1;
        int16_t fid = delta ? (int16_t)(prev_fid + delta) : (int16_t)zigzag_decode64(u); prev_fid = fid;
        if (fid >= 1 && fid <= 3 && ftype == 5) { if (read_uvarint64(pp, end, &u) != 0) return -1;
            int32_t v = (int32_t)zigzag_decode64(u);
            if (fid == 1) out->page_type = v; else if (fid == 2) out->uncomp_size = v; else out->comp_size = v;
        } else if ((fid == 5 || fid == 7) && ftype == 12) { int16_t sp = 0; while (*pp < end) { uint8_t sh = *(*pp)++;
                if (sh == 0) break; uint8_t sd = sh >> 4, st = sh & 0x0Fu; if (!sd && read_uvarint64(pp, end, &u) != 0) return -1;
                int16_t sf = sd ? (int16_t)(sp + sd) : (int16_t)zigzag_decode64(u); sp = sf;
                if (sf >= 1 && sf <= 4 && st == 5 && (fid == 5 || sf <= 2)) { if (read_uvarint64(pp, end, &u) != 0) return -1;
                    int32_t v = (int32_t)zigzag_decode64(u); if (sf == 1) out->num_values = v; else if (sf == 2) out->encoding = v;
                    else if (sf == 3) out->def_encoding = v; else out->rep_encoding = v;
                } else if (skip_compact_value(pp, end, st, 1) != 0) return -1; }
        } else if (skip_compact_value(pp, end, ftype, 0) != 0) return -1; } return -1; }
static int decode_rle_hybrid(const uint8_t **pp, const uint8_t *end, int bw, int32_t count, uint32_t *dst, int req_ones) {
    if (count == 0) return 0; if (bw == 0) { if (req_ones) return -1; if (dst) memset(dst, 0, (size_t)count * 4u); return 0; }
    if (bw < 0 || bw > 32) return -1; const uint8_t *p = *pp; int32_t done = 0; int wb = (bw + 7) >> 3;
    uint64_t mask = (bw == 32) ? 0xFFFFFFFFull : ((1ull << bw) - 1ull), hdr = 0; while (done < count) {
        if (read_uvarint64(&p, end, &hdr) != 0) return -1; if ((hdr & 1ull) == 0) { uint64_t rl = hdr >> 1; uint32_t val = 0;
            if (rl == 0 || (size_t)(end - p) < (size_t)wb) return -1;
            for (int b = 0; b < wb; b++) val |= ((uint32_t)p[b]) << (b * 8); p += wb;
            int32_t take = (rl > (uint64_t)(count - done)) ? (count - done) : (int32_t)rl;
            if (req_ones && val != 1u && take > 0) return -1; if (dst) for (int32_t i = 0; i < take; i++) dst[done + i] = val;
            done += take; } else { uint64_t groups = hdr >> 1, bc = groups * (uint64_t)bw, bb = 0;
            if (groups == 0 || (uint64_t)(end - p) < bc) return -1;
            int32_t take = (groups * 8ull > (uint64_t)(count - done)) ? (count - done) : (int32_t)(groups * 8ull);
            int bits = 0; size_t bpos = 0; for (int32_t i = 0; i < take; i++) {
                while (bits < bw) { if (bpos >= bc) return -1; bb |= ((uint64_t)p[bpos++]) << bits; bits += 8; }
                uint32_t v = (uint32_t)(bb & mask); bb >>= bw; bits -= bw; if (req_ones && v != 1u) return -1;
                if (dst) dst[done + i] = v; } p += bc; done += take; } } *pp = p; return 0; }
HALO_EXPORT int halo_read_parquet_strings(const char *path, const int64_t *params, void **out_ptrs, int64_t *out_meta) {
    int64_t chunk_start = params[0], chunk_comp_size = params[1]; int32_t num_rows = (int32_t)params[2];
    int is_snappy = (int)params[3], max_def_level = (int)params[4], num_threads = (int)params[5];
    if (num_rows < 0 || max_def_level < 0 || max_def_level > 1) return -1; int fd = open(path, O_RDONLY); if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || chunk_start < 0 || chunk_start + chunk_comp_size > st.st_size) { close(fd); return -1; }
    if (num_rows == 0) { close(fd);
        int32_t *offs = (int32_t *)halo_aligned_alloc64(4); uint8_t *dat = (uint8_t *)halo_aligned_alloc64(64);
        if (!offs || !dat) { free(offs); free(dat); return -1; }
        offs[0] = 0; out_ptrs[0] = offs; out_ptrs[1] = dat; out_meta[0] = 0; out_meta[1] = 0; return 0; }
    const uint8_t *file_map = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (file_map == MAP_FAILED) return -1; int rc = -1;
    uint8_t *dict_uncomp = NULL, *tmp_page = NULL, *data_buf = NULL, peek_buf[256];
    const uint8_t **dict_ptrs = NULL; uint32_t *dict_lens = NULL;
    int32_t dict_count = 0, pages_cap = 512, num_pages = 0, total_vals = 0; void *offs_buf = NULL; pthread_t *tids = NULL;
    DataPageTask *pages = (DataPageTask *)calloc((size_t)pages_cap, sizeof(DataPageTask)); if (!pages) goto cleanup;
    const uint8_t *p = file_map + chunk_start, *chunk_end = p + chunk_comp_size; size_t running_str_bytes = 0;
    while (p < chunk_end && total_vals < num_rows) { ParsedPageHdr hdr;
        if (parse_page_header(&p, chunk_end, &hdr) != 0 || hdr.comp_size < 0 || hdr.uncomp_size < 0 || (int64_t)(chunk_end - p) < hdr.comp_size) goto cleanup;
        const uint8_t *payload = p; p += hdr.comp_size; if (hdr.page_type == 2) {
            if (dict_ptrs != NULL || (hdr.encoding != 0 && hdr.encoding != 2) || hdr.num_values < 0) goto cleanup;
            dict_count = hdr.num_values; dict_uncomp = (uint8_t *)malloc((size_t)hdr.uncomp_size + 1u);
            dict_ptrs = (const uint8_t **)malloc(((size_t)dict_count + 1u) * sizeof(uint8_t *));
            dict_lens = (uint32_t *)malloc(((size_t)dict_count + 1u) * sizeof(uint32_t));
            if (!dict_uncomp || !dict_ptrs || !dict_lens) goto cleanup;
            if (is_snappy) { if (halo_snappy_decompress_lim(payload, (size_t)hdr.comp_size, dict_uncomp, (size_t)hdr.uncomp_size, 1, NULL) != 0) goto cleanup; }
            else if (hdr.comp_size != hdr.uncomp_size) goto cleanup; else memcpy(dict_uncomp, payload, (size_t)hdr.uncomp_size);
            const uint8_t *dq = dict_uncomp, *dq_end = dict_uncomp + hdr.uncomp_size; for (int32_t k = 0; k < dict_count; k++) {
                uint32_t slen = 0; if ((size_t)(dq_end - dq) < 4u) goto cleanup; memcpy(&slen, dq, 4); dq += 4;
                if ((size_t)(dq_end - dq) < slen) goto cleanup; dict_ptrs[k] = dq; dict_lens[k] = slen; dq += slen; }
        } else if (hdr.page_type == 0) {
            if (hdr.num_values < 0 || !(hdr.encoding == 0 || hdr.encoding == 2 || hdr.encoding == 8)) goto cleanup;
            if (!is_snappy && hdr.comp_size != hdr.uncomp_size) goto cleanup;
            if (max_def_level == 1 && hdr.def_encoding != 3 && hdr.num_values > 0) goto cleanup; if (num_pages == pages_cap) {
                pages_cap *= 2; DataPageTask *np = (DataPageTask *)realloc(pages, (size_t)pages_cap * sizeof(DataPageTask));
                if (!np) goto cleanup; memset(np + num_pages, 0, (size_t)(pages_cap - num_pages) * sizeof(DataPageTask));
                pages = np; } DataPageTask *pg = &pages[num_pages++];
            pg->comp_ptr = payload; pg->comp_size = hdr.comp_size; pg->uncomp_size = hdr.uncomp_size;
            pg->num_values = hdr.num_values; pg->row_start = total_vals; pg->encoding = hdr.encoding;
            pg->dst_byte_off = running_str_bytes; total_vals += hdr.num_values; if (hdr.num_values == 0) continue;
            if (hdr.encoding == 0) { uint32_t skip = 0; if (max_def_level == 1) {
                    size_t got = (size_t)hdr.uncomp_size; const uint8_t *hsrc = payload; if (is_snappy) {
                        if (halo_snappy_decompress_lim(payload, (size_t)hdr.comp_size, peek_buf, sizeof(peek_buf), 0, &got) != 0) goto cleanup;
                        hsrc = peek_buf; } if (got < 4u) goto cleanup; uint32_t rle_len = 0; memcpy(&rle_len, hsrc, 4);
                    if (4u + (size_t)rle_len > got) { if ((size_t)hdr.uncomp_size < 4u + (size_t)rle_len) goto cleanup;
                        tmp_page = (uint8_t *)realloc(tmp_page, (size_t)hdr.uncomp_size);
                        if (!tmp_page || halo_snappy_decompress_lim(payload, (size_t)hdr.comp_size, tmp_page, (size_t)hdr.uncomp_size, 1, NULL) != 0) goto cleanup;
                        hsrc = tmp_page; } const uint8_t *def_p = hsrc + 4;
                    if (decode_rle_hybrid(&def_p, hsrc + 4 + rle_len, 1, hdr.num_values, NULL, 1) != 0) goto cleanup;
                    skip = 4u + rle_len; } size_t min_b = (size_t)skip + 4u * (size_t)hdr.num_values;
                if ((size_t)hdr.uncomp_size < min_b) goto cleanup;
                pg->plain_skip = skip; pg->str_bytes = (size_t)hdr.uncomp_size - min_b; running_str_bytes += pg->str_bytes;
            } else { if (!dict_ptrs) goto cleanup; const uint8_t *ubuf = payload; if (is_snappy) {
                    tmp_page = (uint8_t *)realloc(tmp_page, (size_t)hdr.uncomp_size + 1u);
                    if (!tmp_page || halo_snappy_decompress_lim(payload, (size_t)hdr.comp_size, tmp_page, (size_t)hdr.uncomp_size, 1, NULL) != 0) goto cleanup;
                    ubuf = tmp_page; } const uint8_t *q = ubuf, *q_end = ubuf + hdr.uncomp_size; if (max_def_level == 1) {
                    uint32_t rle_len = 0; if ((size_t)(q_end - q) < 4u) goto cleanup; memcpy(&rle_len, q, 4); q += 4;
                    if ((size_t)(q_end - q) < rle_len) goto cleanup; const uint8_t *def_p = q;
                    if (decode_rle_hybrid(&def_p, q + rle_len, 1, hdr.num_values, NULL, 1) != 0) goto cleanup; q += rle_len; }
                if (q >= q_end) goto cleanup; int bw = (int)(*q++); pg->dict_idx = (uint32_t *)malloc((size_t)hdr.num_values * 4u);
                if (!pg->dict_idx || decode_rle_hybrid(&q, q_end, bw, hdr.num_values, pg->dict_idx, 0) != 0) goto cleanup;
                size_t psum = 0; for (int32_t j = 0; j < hdr.num_values; j++) {
                    if (pg->dict_idx[j] >= (uint32_t)dict_count) goto cleanup; psum += dict_lens[pg->dict_idx[j]]; }
                pg->str_bytes = psum; running_str_bytes += psum; } } else goto cleanup; }
    if (total_vals != num_rows) goto cleanup; int is_large = (running_str_bytes > 0x7FFFFFFFull) ? 1 : 0;
    offs_buf = halo_aligned_alloc64((size_t)(num_rows + 1) * (is_large ? 8u : 4u));
    data_buf = (uint8_t *)halo_aligned_alloc64(running_str_bytes + 64u); if (!offs_buf || !data_buf) goto cleanup;
    memset(data_buf + running_str_bytes, 0, 64u);
    ParquetJob job = { pages, num_pages, 0, NULL, NULL, 0, is_snappy, is_large, dict_ptrs, dict_lens, data_buf };
    if (is_large) { job.offs64 = (int64_t *)offs_buf; job.offs64[num_rows] = (int64_t)running_str_bytes; }
    else { job.offs32 = (int32_t *)offs_buf; job.offs32[num_rows] = (int32_t)running_str_bytes; }
    int nt = num_threads < 1 ? 1 : (num_threads > num_pages ? num_pages : num_threads); if (nt < 1) nt = 1;
    tids = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t)); if (!tids) goto cleanup;
    for (int t = 1; t < nt; t++) pthread_create(&tids[t], NULL, halo_parquet_decode_worker, &job);
    halo_parquet_decode_worker(&job); for (int t = 1; t < nt; t++) pthread_join(tids[t], NULL); if (job.err_flag) goto cleanup;
    out_ptrs[0] = offs_buf; out_ptrs[1] = data_buf; out_meta[0] = (int64_t)running_str_bytes; out_meta[1] = is_large;
    offs_buf = NULL; data_buf = NULL; rc = 0; cleanup: if (pages) for (int32_t i = 0; i < num_pages; i++) free(pages[i].dict_idx);
    free(pages); free(tmp_page); free(dict_uncomp); free(dict_ptrs); free(dict_lens); free(tids); free(offs_buf); free(data_buf);
    munmap((void *)file_map, (size_t)st.st_size); return rc; }
"""

PARQUET_C_UNITS: tuple[tuple[str, str, str], ...] = (
    ("pq_snappy", _C_PQ_SNAPPY, "-O1"),
    ("pq_reader", _C_PQ_READER, "-O1"),
)


def read_local_parquet_table_fast(path: str, num_threads: int) -> pa.Table:
    """Read a local Parquet file using 1-pass L2-cached Snappy page decoding on single-group string tables."""
    if not has_loaded_c_lib("halo_read_parquet_strings") and os.path.getsize(path) < 1_048_576:
        return pq.read_table(path, memory_map=True, use_threads=True)
    pf = pq.ParquetFile(path, memory_map=True)
    md, lib = pf.metadata, load_compiled_c_lib(PARQUET_C_UNITS, "halo_read_parquet_strings", key="pq")
    if lib is not None and md.num_row_groups == 1 and md.num_columns > 0:
        rg, schema, arrow_schema, specs = md.row_group(0), pf.schema, pf.schema_arrow, []
        for idx in range(rg.num_columns):
            cm, cs, af = rg.column(idx), schema.column(idx), arrow_schema.field(idx)
            is_str = pa.types.is_string(af.type) or pa.types.is_large_string(af.type)
            ok_col = (cm.physical_type, cs.max_repetition_level) == ("BYTE_ARRAY", 0)
            if not (
                ok_col
                and is_str
                and cm.compression in ("SNAPPY", "UNCOMPRESSED")
                and cs.max_definition_level in (0, 1)
            ):
                specs = []
                break
            off = (
                cm.dictionary_page_offset
                if (cm.has_dictionary_page and cm.dictionary_page_offset is not None)
                else cm.data_page_offset
            )
            pvals = (
                int(off),
                int(cm.total_compressed_size),
                int(cm.num_values),
                int(cm.compression == "SNAPPY"),
                int(cs.max_definition_level),
                max(1, num_threads),
            )
            specs.append((af.name, af.type, pvals))
        if specs:
            arrays, names, path_b = [], [], os.fsencode(path)
            for name, arrow_type, pvals in specs:
                params, out_ptrs, out_meta = (
                    (ctypes.c_int64 * 6)(*pvals),
                    (ctypes.c_void_p * 2)(),
                    (ctypes.c_int64 * 2)(),
                )
                if lib.halo_read_parquet_strings(path_b, params, out_ptrs, out_meta) != 0:
                    arrays = []
                    break
                nrows, tot, large = pvals[2], int(out_meta[0]), bool(out_meta[1])
                atype = pa.large_string() if large else pa.string()
                o_pa = foreign_pa_buffer(out_ptrs[0], (nrows + 1) * (8 if large else 4), lib)
                arr = pa.Array.from_buffers(atype, nrows, [None, o_pa, foreign_pa_buffer(out_ptrs[1], tot, lib)])
                arrays.append(arr if atype == arrow_type else arr.cast(arrow_type))
                names.append(name)
            if arrays:
                return pa.Table.from_arrays(arrays, names=names)
    return pq.read_table(path, memory_map=True, use_threads=True)


def fast_parquet_file_fingerprint(path: str, table: pa.Table) -> str | None:
    """Compute a fast 16-hex dataset fingerprint on multi-MB local Parquet files without re-serializing Arrow RAM."""
    try:
        st = os.stat(path)
        if st.st_size <= 2_097_152:
            return None
        sha = hashlib.md5(
            f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{table.num_rows}|{table.schema}".encode()
        )
        with open(path, "rb") as fh:
            sha.update(fh.read(65536))
            fh.seek(max(0, st.st_size - 65536))
            sha.update(fh.read(65536))
        return sha.hexdigest()[:16]
    except OSError:
        return None
