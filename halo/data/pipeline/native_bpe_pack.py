"""Native C99 multi-threaded Snappy Parquet reader, Tekken ByteLevel BPE encoder, and exact BFD packer."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.pipeline.unicode_tables import tekken_unicode_categories

logger = logging.getLogger(__name__)

TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_native_state: dict[str, Any] = {}
_bpe_handles: dict[tuple[str, int, int], ctypes.c_void_p] = {}

_C_COMMON_H = r"""
#ifndef HALO_NATIVE_COMMON_H
#define HALO_NATIVE_COMMON_H
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define F_U          0x01u
#define F_W          0x02u
#define F_N          0x04u
#define F_WS         0x08u
#define F_CRLF       0x10u
#define F_P          0x20u
#define F_Q          0x40u
#define F_CRLF_SLASH 0x80u

extern uint8_t g_uflags[0x110000];
extern int g_uflags_ready;

void *halo_aligned_alloc64(size_t size);
void halo_free(void *ptr);

static inline uint32_t fnv1a32_nz(const uint8_t *data, uint32_t len) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

static inline uint64_t hash_pair64(uint64_t pair) {
    pair ^= pair >> 33;
    pair *= 0xff51afd7ed558ccdull;
    pair ^= pair >> 33;
    pair *= 0xc4ceb9fe1a85ec53ull;
    pair ^= pair >> 33;
    return pair ? pair : 1ull;
}

typedef struct {
    uint32_t hash32;
    uint32_t str_off;
    uint16_t len;
    uint8_t inline2[2];
    int32_t id;
} VocabSlot;

typedef struct {
    uint64_t pair;
    uint32_t rank;
    int32_t new_id;
} MergeSlot;

typedef struct {
    int32_t child[256];
    int32_t tok_id;
} AddedTrieNode;

typedef struct {
    int16_t cp_to_byte[512];
    int32_t byte_id[256];
    uint8_t *str_arena;
    size_t arena_used;
    size_t arena_cap;

    VocabSlot *vocab_ht;
    uint32_t vocab_mask;
    uint32_t max_vocab_len;

    MergeSlot *merge_ht;
    uint32_t merge_mask;

    AddedTrieNode *trie;
    int32_t trie_count;
    int32_t trie_cap;
    uint8_t added_first[256];
    uint8_t *is_special_id;
    int32_t special_cap;

    int ignore_merges;
    int32_t vocab_size;
} TekkenBPE;

static inline int vocab_slot_matches(const TekkenBPE *bpe, const VocabSlot *s, const uint8_t *bytes, uint32_t len) {
    if (len <= 2u) {
        return (len == 0u) || (s->inline2[0] == bytes[0] && (len == 1u || s->inline2[1] == bytes[1]));
    }
    if (s->inline2[0] != bytes[0] || s->inline2[1] != bytes[1]) return 0;
    return memcmp(bpe->str_arena + s->str_off + 2u, bytes + 2u, len - 2u) == 0;
}

static inline int32_t vocab_lookup(const TekkenBPE *bpe, uint32_t h32, const uint8_t *bytes, uint32_t len) {
    if (len > 65535u) return -1;
    uint32_t idx = h32 & bpe->vocab_mask;
    while (1) {
        const VocabSlot *s = &bpe->vocab_ht[idx];
        if (s->hash32 == 0u) return -1;
        if (s->hash32 == h32 && s->len == (uint16_t)len && vocab_slot_matches(bpe, s, bytes, len)) {
            return s->id;
        }
        idx = (idx + 1u) & bpe->vocab_mask;
    }
}

static inline uint32_t merge_lookup(const TekkenBPE *bpe, int32_t a, int32_t b, int32_t *out_new_id) {
    uint64_t pair = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)hash_pair64(pair) & bpe->merge_mask;
    while (1) {
        const MergeSlot *m = &bpe->merge_ht[idx];
        if (m->rank == UINT32_MAX) return UINT32_MAX;
        if (m->pair == pair) {
            *out_new_id = m->new_id;
            return m->rank;
        }
        idx = (idx + 1u) & bpe->merge_mask;
    }
}

#endif
"""

_C_PART_PARQUET = r"""
#include "halo_native_common.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void *halo_aligned_alloc64(size_t size) {
    void *ptr = NULL;
    size_t actual = size ? size : 64;
    if (posix_memalign(&ptr, 64, actual) != 0) return NULL;
#ifdef MADV_HUGEPAGE
    if (actual >= (2u << 20)) {
        uintptr_t a = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
        uintptr_t b = ((uintptr_t)ptr + actual) & ~(uintptr_t)4095u;
        if (b > a) madvise((void *)a, (size_t)(b - a), MADV_HUGEPAGE);
    }
#endif
    return ptr;
}

void halo_free(void *ptr) {
    free(ptr);
}

/* ---------------- Snappy + Parquet V1 BYTE_ARRAY Reader ---------------- */

static inline int read_uvarint64(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t val = 0;
    int shift = 0;
    while (p < end && shift < 64) {
        uint8_t b = *p++;
        val |= ((uint64_t)(b & 0x7Fu)) << shift;
        if (!(b & 0x80u)) {
            *pp = p;
            *out = val;
            return 0;
        }
        shift += 7;
    }
    return -1;
}

static inline int64_t zigzag_decode64(uint64_t n) {
    return (int64_t)((n >> 1) ^ (~(n & 1ull) + 1ull));
}

static int skip_compact_value(const uint8_t **pp, const uint8_t *end, uint8_t type, int depth) {
    if (depth > 16 || *pp > end) return -1;
    uint64_t u = 0;
    switch (type) {
        case 1:
        case 2:
            return 0;
        case 3:
            if (*pp >= end) return -1;
            (*pp)++;
            return 0;
        case 4:
        case 5:
        case 6:
            return read_uvarint64(pp, end, &u);
        case 7:
            if ((size_t)(end - *pp) < 8) return -1;
            *pp += 8;
            return 0;
        case 8:
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            if ((uint64_t)(end - *pp) < u) return -1;
            *pp += u;
            return 0;
        case 9:
        case 10: {
            if (*pp >= end) return -1;
            uint8_t lh = *(*pp)++;
            uint64_t cnt = lh >> 4;
            uint8_t et = lh & 0x0Fu;
            if (cnt == 15 && read_uvarint64(pp, end, &cnt) != 0) return -1;
            for (uint64_t i = 0; i < cnt; i++) {
                if (skip_compact_value(pp, end, et, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 11: {
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            if (u == 0) return 0;
            if (*pp >= end) return -1;
            uint8_t kv = *(*pp)++;
            uint8_t kt = kv >> 4, vt = kv & 0x0Fu;
            for (uint64_t i = 0; i < u; i++) {
                if (skip_compact_value(pp, end, kt, depth + 1) != 0) return -1;
                if (skip_compact_value(pp, end, vt, depth + 1) != 0) return -1;
            }
            return 0;
        }
        case 12: {
            while (*pp < end) {
                uint8_t h = *(*pp)++;
                if (h == 0) return 0;
                if ((h >> 4) == 0) {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                }
                if (skip_compact_value(pp, end, h & 0x0Fu, depth + 1) != 0) return -1;
            }
            return -1;
        }
        default:
            return -1;
    }
}

typedef struct {
    int32_t page_type;
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;
    int32_t def_encoding;
    int32_t rep_encoding;
} ParsedPageHdr;

static int parse_page_header(const uint8_t **pp, const uint8_t *end, ParsedPageHdr *out) {
    memset(out, 0, sizeof(*out));
    out->page_type = -1;
    int16_t prev_fid = 0;
    uint64_t u = 0;
    while (*pp < end) {
        uint8_t h = *(*pp)++;
        if (h == 0) return 0;
        uint8_t delta = h >> 4;
        uint8_t ftype = h & 0x0Fu;
        int16_t fid;
        if (delta != 0) {
            fid = (int16_t)(prev_fid + delta);
        } else {
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            fid = (int16_t)zigzag_decode64(u);
        }
        prev_fid = fid;
        if (fid == 1 && ftype == 5) {
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            out->page_type = (int32_t)zigzag_decode64(u);
        } else if (fid == 2 && ftype == 5) {
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            out->uncomp_size = (int32_t)zigzag_decode64(u);
        } else if (fid == 3 && ftype == 5) {
            if (read_uvarint64(pp, end, &u) != 0) return -1;
            out->comp_size = (int32_t)zigzag_decode64(u);
        } else if ((fid == 5 || fid == 7) && ftype == 12) {
            int16_t sub_prev = 0;
            while (*pp < end) {
                uint8_t sh = *(*pp)++;
                if (sh == 0) break;
                uint8_t sdelta = sh >> 4;
                uint8_t stype = sh & 0x0Fu;
                int16_t sfid;
                if (sdelta != 0) {
                    sfid = (int16_t)(sub_prev + sdelta);
                } else {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                    sfid = (int16_t)zigzag_decode64(u);
                }
                sub_prev = sfid;
                if (sfid == 1 && stype == 5) {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                    out->num_values = (int32_t)zigzag_decode64(u);
                } else if (sfid == 2 && stype == 5) {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                    out->encoding = (int32_t)zigzag_decode64(u);
                } else if (fid == 5 && sfid == 3 && stype == 5) {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                    out->def_encoding = (int32_t)zigzag_decode64(u);
                } else if (fid == 5 && sfid == 4 && stype == 5) {
                    if (read_uvarint64(pp, end, &u) != 0) return -1;
                    out->rep_encoding = (int32_t)zigzag_decode64(u);
                } else {
                    if (skip_compact_value(pp, end, stype, 1) != 0) return -1;
                }
            }
        } else {
            if (skip_compact_value(pp, end, ftype, 0) != 0) return -1;
        }
    }
    return -1;
}

static int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_expected) {
    const uint8_t *p = src;
    const uint8_t *src_end = src + src_len;
    uint64_t ulen = 0;
    if (read_uvarint64(&p, src_end, &ulen) != 0) return -1;
    if (ulen != dst_expected) return -1;
    uint8_t *op = dst;
    uint8_t *op_end = dst + dst_expected;
    while (p < src_end) {
        uint8_t tag = *p++;
        uint8_t tag_type = tag & 0x03u;
        if (tag_type == 0) {
            uint32_t len = (tag >> 2) + 1u;
            if (len > 60u) {
                uint32_t extra_bytes = len - 60u;
                if ((size_t)(src_end - p) < extra_bytes) return -1;
                len = 0;
                for (uint32_t b = 0; b < extra_bytes; b++) {
                    len |= ((uint32_t)p[b]) << (b * 8u);
                }
                len += 1u;
                p += extra_bytes;
            }
            if ((size_t)(src_end - p) < len || (size_t)(op_end - op) < len) return -1;
            memcpy(op, p, len);
            p += len;
            op += len;
        } else {
            uint32_t len = 0, offset = 0;
            if (tag_type == 1) {
                if (p >= src_end) return -1;
                len = ((tag >> 2) & 0x07u) + 4u;
                offset = (((uint32_t)(tag & 0xE0u)) << 3) | (uint32_t)(*p++);
            } else if (tag_type == 2) {
                if ((size_t)(src_end - p) < 2) return -1;
                len = (tag >> 2) + 1u;
                offset = (uint32_t)p[0] | (((uint32_t)p[1]) << 8);
                p += 2;
            } else {
                if ((size_t)(src_end - p) < 4) return -1;
                len = (tag >> 2) + 1u;
                memcpy(&offset, p, 4);
                p += 4;
            }
            if (offset == 0 || (size_t)(op - dst) < offset || (size_t)(op_end - op) < len) return -1;
            const uint8_t *match = op - offset;
            if (offset >= len) {
                memcpy(op, match, len);
                op += len;
            } else {
                for (uint32_t i = 0; i < len; i++) {
                    op[i] = match[i];
                }
                op += len;
            }
        }
    }
    return (op == op_end) ? 0 : -1;
}

static int decode_rle_hybrid(
    const uint8_t **pp,
    const uint8_t *end,
    int bit_width,
    int32_t count,
    uint32_t *dst_or_null,
    int require_all_ones
) {
    if (count == 0) return 0;
    if (bit_width == 0) {
        if (require_all_ones) return -1;
        if (dst_or_null) memset(dst_or_null, 0, (size_t)count * sizeof(uint32_t));
        return 0;
    }
    if (bit_width < 0 || bit_width > 32) return -1;
    const uint8_t *p = *pp;
    int32_t done = 0;
    uint64_t mask = (bit_width == 32) ? 0xFFFFFFFFull : ((1ull << bit_width) - 1ull);
    int width_bytes = (bit_width + 7) >> 3;

    while (done < count) {
        uint64_t hdr = 0;
        if (read_uvarint64(&p, end, &hdr) != 0) return -1;
        if ((hdr & 1ull) == 0) {
            uint64_t run_len = hdr >> 1;
            if (run_len == 0 || (size_t)(end - p) < (size_t)width_bytes) return -1;
            uint32_t val = 0;
            for (int b = 0; b < width_bytes; b++) {
                val |= ((uint32_t)p[b]) << (b * 8);
            }
            p += width_bytes;
            int32_t take = (run_len > (uint64_t)(count - done)) ? (count - done) : (int32_t)run_len;
            if (require_all_ones && val != 1u && take > 0) return -1;
            if (dst_or_null) {
                for (int32_t i = 0; i < take; i++) dst_or_null[done + i] = val;
            }
            done += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups == 0) return -1;
            uint64_t total_vals = groups * 8ull;
            uint64_t byte_cnt = groups * (uint64_t)bit_width;
            if ((uint64_t)(end - p) < byte_cnt) return -1;
            int32_t take = (total_vals > (uint64_t)(count - done)) ? (count - done) : (int32_t)total_vals;
            uint64_t bit_buf = 0;
            int bits = 0;
            size_t bpos = 0;
            for (int32_t i = 0; i < take; i++) {
                while (bits < bit_width) {
                    if (bpos >= byte_cnt) return -1;
                    bit_buf |= ((uint64_t)p[bpos++]) << bits;
                    bits += 8;
                }
                uint32_t v = (uint32_t)(bit_buf & mask);
                bit_buf >>= bit_width;
                bits -= bit_width;
                if (require_all_ones && v != 1u) return -1;
                if (dst_or_null) dst_or_null[done + i] = v;
            }
            p += byte_cnt;
            done += take;
        }
    }
    *pp = p;
    return 0;
}

typedef struct {
    const uint8_t *comp_ptr;
    int32_t comp_size;
    int32_t uncomp_size;
    size_t uncomp_off;
    int32_t num_values;
    int32_t row_start;
    int32_t encoding;
    const uint8_t *plain_ptr;
    uint32_t *dict_idx;
} DataPageTask;

typedef struct {
    DataPageTask *pages;
    int32_t num_pages;
    int32_t next_page;
    int err_flag;
    int is_snappy;
    int max_def_level;
    uint8_t *uncomp_arena;
    const uint8_t **dict_ptrs;
    const uint32_t *dict_lens;
    int32_t dict_count;
    uint32_t *row_lens;
    const int32_t *offs32;
    const int64_t *offs64;
    int is_large;
    uint8_t *out_data;
} ParquetJob;

static void *parquet_pass1_worker(void *arg) {
    ParquetJob *job = (ParquetJob *)arg;
    while (!__atomic_load_n(&job->err_flag, __ATOMIC_RELAXED)) {
        int32_t idx = __atomic_fetch_add(&job->next_page, 1, __ATOMIC_RELAXED);
        if (idx >= job->num_pages) break;
        DataPageTask *pg = &job->pages[idx];
        if (pg->num_values == 0) continue;

        uint8_t *ubuf = job->uncomp_arena + pg->uncomp_off;
        if (job->is_snappy) {
            if (snappy_decompress(pg->comp_ptr, (size_t)pg->comp_size, ubuf, (size_t)pg->uncomp_size) != 0) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
        } else {
            if (pg->comp_size != pg->uncomp_size) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            memcpy(ubuf, pg->comp_ptr, (size_t)pg->uncomp_size);
        }

        const uint8_t *q = ubuf;
        const uint8_t *q_end = ubuf + pg->uncomp_size;

        if (job->max_def_level == 1) {
            if ((size_t)(q_end - q) < 4) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            uint32_t rle_len = 0;
            memcpy(&rle_len, q, 4);
            q += 4;
            if ((size_t)(q_end - q) < rle_len) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            const uint8_t *def_p = q;
            if (decode_rle_hybrid(&def_p, q + rle_len, 1, pg->num_values, NULL, 1) != 0) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            q += rle_len;
        }

        if (pg->encoding == 0) {
            pg->plain_ptr = q;
            for (int32_t j = 0; j < pg->num_values; j++) {
                if ((size_t)(q_end - q) < 4) {
                    __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t slen = 0;
                memcpy(&slen, q, 4);
                q += 4;
                if ((size_t)(q_end - q) < slen) {
                    __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                    break;
                }
                job->row_lens[pg->row_start + j] = slen;
                q += slen;
            }
        } else if (pg->encoding == 8 || pg->encoding == 2) {
            if (!job->dict_ptrs || q >= q_end) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            int bw = (int)(*q++);
            pg->dict_idx = (uint32_t *)malloc((size_t)pg->num_values * sizeof(uint32_t));
            if (!pg->dict_idx || decode_rle_hybrid(&q, q_end, bw, pg->num_values, pg->dict_idx, 0) != 0) {
                __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t j = 0; j < pg->num_values; j++) {
                uint32_t did = pg->dict_idx[j];
                if (did >= (uint32_t)job->dict_count) {
                    __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
                    break;
                }
                job->row_lens[pg->row_start + j] = job->dict_lens[did];
            }
        } else {
            __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED);
            break;
        }
    }
    return NULL;
}

static void *parquet_pass2_worker(void *arg) {
    ParquetJob *job = (ParquetJob *)arg;
    while (1) {
        int32_t idx = __atomic_fetch_add(&job->next_page, 1, __ATOMIC_RELAXED);
        if (idx >= job->num_pages) break;
        DataPageTask *pg = &job->pages[idx];
        if (pg->num_values == 0) continue;

        size_t dst_off = job->is_large ? (size_t)job->offs64[pg->row_start] : (size_t)job->offs32[pg->row_start];
        uint8_t *dst = job->out_data + dst_off;

        if (pg->encoding == 0) {
            const uint8_t *q = pg->plain_ptr;
            for (int32_t j = 0; j < pg->num_values; j++) {
                uint32_t slen = 0;
                memcpy(&slen, q, 4);
                q += 4;
                if (slen > 0) memcpy(dst, q, slen);
                dst += slen;
                q += slen;
            }
        } else {
            for (int32_t j = 0; j < pg->num_values; j++) {
                uint32_t did = pg->dict_idx[j];
                uint32_t slen = job->dict_lens[did];
                if (slen > 0) memcpy(dst, job->dict_ptrs[did], slen);
                dst += slen;
            }
        }
    }
    return NULL;
}

int halo_read_parquet_strings(
    const char *path,
    int64_t chunk_start,
    int64_t chunk_comp_size,
    int32_t num_rows,
    int is_snappy,
    int max_def_level,
    int num_threads,
    void **out_offsets,
    uint8_t **out_data,
    int64_t *out_total_bytes,
    int *out_is_large
) {
    if (num_rows < 0 || max_def_level < 0 || max_def_level > 1) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || chunk_start < 0 || chunk_start + chunk_comp_size > st.st_size) {
        close(fd);
        return -1;
    }
    if (num_rows == 0) {
        close(fd);
        int32_t *offs = (int32_t *)halo_aligned_alloc64(sizeof(int32_t));
        uint8_t *dat = (uint8_t *)halo_aligned_alloc64(64);
        if (!offs || !dat) { free(offs); free(dat); return -1; }
        offs[0] = 0;
        *out_offsets = offs;
        *out_data = dat;
        *out_total_bytes = 0;
        *out_is_large = 0;
        return 0;
    }

    const uint8_t *file_map = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_map == MAP_FAILED) return -1;

    const uint8_t *p = file_map + chunk_start;
    const uint8_t *chunk_end = p + chunk_comp_size;

    uint8_t *dict_uncomp = NULL;
    const uint8_t **dict_ptrs = NULL;
    uint32_t *dict_lens = NULL;
    int32_t dict_count = 0;

    int32_t pages_cap = 512, num_pages = 0;
    DataPageTask *pages = (DataPageTask *)calloc((size_t)pages_cap, sizeof(DataPageTask));
    if (!pages) { munmap((void *)file_map, (size_t)st.st_size); return -1; }

    size_t total_uncomp = 0;
    int32_t total_vals = 0;
    int ok = 1;

    while (p < chunk_end && total_vals < num_rows) {
        ParsedPageHdr hdr;
        if (parse_page_header(&p, chunk_end, &hdr) != 0) { ok = 0; break; }
        if (hdr.comp_size < 0 || hdr.uncomp_size < 0 || (int64_t)(chunk_end - p) < hdr.comp_size) {
            ok = 0;
            break;
        }
        const uint8_t *payload = p;
        p += hdr.comp_size;

        if (hdr.page_type == 2) {
            if (dict_ptrs != NULL || (hdr.encoding != 0 && hdr.encoding != 2) || hdr.num_values < 0) {
                ok = 0;
                break;
            }
            dict_count = hdr.num_values;
            dict_uncomp = (uint8_t *)malloc((size_t)hdr.uncomp_size + 1);
            dict_ptrs = (const uint8_t **)malloc(((size_t)dict_count + 1) * sizeof(uint8_t *));
            dict_lens = (uint32_t *)malloc(((size_t)dict_count + 1) * sizeof(uint32_t));
            if (!dict_uncomp || !dict_ptrs || !dict_lens) { ok = 0; break; }
            if (is_snappy) {
                if (snappy_decompress(payload, (size_t)hdr.comp_size, dict_uncomp, (size_t)hdr.uncomp_size) != 0) {
                    ok = 0;
                    break;
                }
            } else {
                if (hdr.comp_size != hdr.uncomp_size) { ok = 0; break; }
                memcpy(dict_uncomp, payload, (size_t)hdr.uncomp_size);
            }
            const uint8_t *dq = dict_uncomp;
            const uint8_t *dq_end = dict_uncomp + hdr.uncomp_size;
            for (int32_t k = 0; k < dict_count; k++) {
                if ((size_t)(dq_end - dq) < 4) { ok = 0; break; }
                uint32_t slen = 0;
                memcpy(&slen, dq, 4);
                dq += 4;
                if ((size_t)(dq_end - dq) < slen) { ok = 0; break; }
                dict_ptrs[k] = dq;
                dict_lens[k] = slen;
                dq += slen;
            }
            if (!ok) break;
        } else if (hdr.page_type == 0) {
            if (hdr.num_values < 0 || !(hdr.encoding == 0 || hdr.encoding == 2 || hdr.encoding == 8)) {
                ok = 0;
                break;
            }
            if (max_def_level == 1 && hdr.def_encoding != 3 && hdr.num_values > 0) {
                ok = 0;
                break;
            }
            if (num_pages == pages_cap) {
                pages_cap *= 2;
                DataPageTask *np = (DataPageTask *)realloc(pages, (size_t)pages_cap * sizeof(DataPageTask));
                if (!np) { ok = 0; break; }
                pages = np;
            }
            DataPageTask *pg = &pages[num_pages++];
            memset(pg, 0, sizeof(*pg));
            pg->comp_ptr = payload;
            pg->comp_size = hdr.comp_size;
            pg->uncomp_size = hdr.uncomp_size;
            pg->uncomp_off = total_uncomp;
            pg->num_values = hdr.num_values;
            pg->row_start = total_vals;
            pg->encoding = hdr.encoding;
            total_uncomp += (size_t)hdr.uncomp_size;
            total_vals += hdr.num_values;
        } else {
            ok = 0;
            break;
        }
    }

    if (!ok || total_vals != num_rows) {
        free(pages);
        free(dict_uncomp);
        free(dict_ptrs);
        free(dict_lens);
        munmap((void *)file_map, (size_t)st.st_size);
        return -1;
    }

    uint8_t *uncomp_arena = (uint8_t *)halo_aligned_alloc64(total_uncomp ? total_uncomp : 64);
    uint32_t *row_lens = (uint32_t *)malloc((size_t)num_rows * sizeof(uint32_t));
    if (!uncomp_arena || !row_lens) {
        free(uncomp_arena);
        free(row_lens);
        free(pages);
        free(dict_uncomp);
        free(dict_ptrs);
        free(dict_lens);
        munmap((void *)file_map, (size_t)st.st_size);
        return -1;
    }

    int nthreads = num_threads < 1 ? 1 : (num_threads > num_pages ? num_pages : num_threads);
    if (nthreads < 1) nthreads = 1;

    ParquetJob job;
    memset(&job, 0, sizeof(job));
    job.pages = pages;
    job.num_pages = num_pages;
    job.is_snappy = is_snappy;
    job.max_def_level = max_def_level;
    job.uncomp_arena = uncomp_arena;
    job.dict_ptrs = dict_ptrs;
    job.dict_lens = dict_lens;
    job.dict_count = dict_count;
    job.row_lens = row_lens;

    pthread_t *tids = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, parquet_pass1_worker, &job);
    parquet_pass1_worker(&job);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    if (job.err_flag) {
        for (int32_t i = 0; i < num_pages; i++) free(pages[i].dict_idx);
        free(tids);
        free(uncomp_arena);
        free(row_lens);
        free(pages);
        free(dict_uncomp);
        free(dict_ptrs);
        free(dict_lens);
        munmap((void *)file_map, (size_t)st.st_size);
        return -1;
    }

    int64_t total_bytes = 0;
    for (int32_t i = 0; i < num_rows; i++) total_bytes += (int64_t)row_lens[i];

    int is_large = (total_bytes > 0x7FFFFFFFll) ? 1 : 0;
    void *offs_buf = halo_aligned_alloc64((size_t)(num_rows + 1) * (is_large ? sizeof(int64_t) : sizeof(int32_t)));
    uint8_t *data_buf = (uint8_t *)halo_aligned_alloc64((size_t)total_bytes);
    if (!offs_buf || !data_buf) {
        free(offs_buf);
        free(data_buf);
        for (int32_t i = 0; i < num_pages; i++) free(pages[i].dict_idx);
        free(tids);
        free(uncomp_arena);
        free(row_lens);
        free(pages);
        free(dict_uncomp);
        free(dict_ptrs);
        free(dict_lens);
        munmap((void *)file_map, (size_t)st.st_size);
        return -1;
    }

    if (is_large) {
        int64_t *o64 = (int64_t *)offs_buf;
        int64_t cur = 0;
        for (int32_t i = 0; i < num_rows; i++) {
            o64[i] = cur;
            cur += (int64_t)row_lens[i];
        }
        o64[num_rows] = cur;
        job.offs64 = o64;
    } else {
        int32_t *o32 = (int32_t *)offs_buf;
        int32_t cur = 0;
        for (int32_t i = 0; i < num_rows; i++) {
            o32[i] = cur;
            cur += (int32_t)row_lens[i];
        }
        o32[num_rows] = cur;
        job.offs32 = o32;
    }
    job.is_large = is_large;
    job.out_data = data_buf;
    job.next_page = 0;

    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, parquet_pass2_worker, &job);
    parquet_pass2_worker(&job);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    for (int32_t i = 0; i < num_pages; i++) free(pages[i].dict_idx);
    free(tids);
    free(uncomp_arena);
    free(row_lens);
    free(pages);
    free(dict_uncomp);
    free(dict_ptrs);
    free(dict_lens);
    munmap((void *)file_map, (size_t)st.st_size);

    *out_offsets = offs_buf;
    *out_data = data_buf;
    *out_total_bytes = total_bytes;
    *out_is_large = is_large;
    return 0;
}
"""

_C_PART_BPE_LOAD = r"""
#include "halo_native_common.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

uint8_t g_uflags[0x110000];
int g_uflags_ready = 0;

void halo_set_unicode_cats(const uint8_t *cats) {
    /* cats[cp]: 0=OTHER, 1=WS_OTHER, 2=CRLF, 3=LU_LT, 4=LL, 5=LM_LO, 6=M, 7=N */
    for (uint32_t cp = 0; cp < 0x110000u; cp++) {
        uint8_t c = cats[cp];
        uint8_t f = 0;
        if (c == 3 || c == 5 || c == 6) f |= F_U;
        if (c == 4 || c == 5 || c == 6) f |= F_W;
        if (c == 7) f |= F_N;
        if (c == 1 || c == 2) f |= F_WS;
        if (cp == 10u || cp == 13u) f |= F_CRLF | F_CRLF_SLASH;
        if (cp == (uint32_t)'/') f |= F_CRLF_SLASH;
        if (!(c == 2 || c == 3 || c == 4 || c == 5 || c == 7)) f |= F_P;
        if (c == 0 || c == 6) f |= F_Q;
        g_uflags[cp] = f;
    }
    g_uflags_ready = 1;
}

static void init_gpt2_byte_map(int16_t cp_to_byte[512]) {
    for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp_to_byte[b] = (int16_t)b;
        } else {
            cp_to_byte[256 + n] = (int16_t)b;
            n++;
        }
    }
}

static int vocab_insert(TekkenBPE *bpe, const uint8_t *bytes, uint32_t len, int32_t id, int is_special) {
    if (len > 65535u) return -1;
    if (bpe->arena_used + len > bpe->arena_cap) {
        size_t ncap = bpe->arena_cap * 2 + len + 4096;
        uint8_t *na = (uint8_t *)realloc(bpe->str_arena, ncap);
        if (!na) return -1;
        bpe->str_arena = na;
        bpe->arena_cap = ncap;
    }
    uint32_t off = (uint32_t)bpe->arena_used;
    if (len > 0) memcpy(bpe->str_arena + off, bytes, len);
    bpe->arena_used += len;
    if (!is_special && len > bpe->max_vocab_len) bpe->max_vocab_len = len;
    if (!is_special && len == 1) bpe->byte_id[bytes[0]] = id;

    uint32_t h32 = fnv1a32_nz(bytes, len);
    uint32_t idx = h32 & bpe->vocab_mask;
    while (bpe->vocab_ht[idx].hash32 != 0u) {
        if (bpe->vocab_ht[idx].hash32 == h32 && bpe->vocab_ht[idx].len == (uint16_t)len &&
            vocab_slot_matches(bpe, &bpe->vocab_ht[idx], bytes, len)) {
            int32_t cur_id = bpe->vocab_ht[idx].id;
            int cur_spec = (cur_id >= 0 && cur_id < bpe->special_cap && bpe->is_special_id[cur_id]);
            if (!is_special || cur_spec) {
                bpe->vocab_ht[idx].id = id;
            }
            return 0;
        }
        idx = (idx + 1u) & bpe->vocab_mask;
    }
    bpe->vocab_ht[idx].hash32 = h32;
    bpe->vocab_ht[idx].str_off = off;
    bpe->vocab_ht[idx].len = (uint16_t)len;
    bpe->vocab_ht[idx].inline2[0] = (len >= 1u) ? bytes[0] : 0u;
    bpe->vocab_ht[idx].inline2[1] = (len >= 2u) ? bytes[1] : 0u;
    bpe->vocab_ht[idx].id = id;
    return 0;
}

static void merge_insert(TekkenBPE *bpe, int32_t a, int32_t b, uint32_t rank, int32_t new_id) {
    uint64_t pair = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    uint32_t idx = (uint32_t)hash_pair64(pair) & bpe->merge_mask;
    while (bpe->merge_ht[idx].rank != UINT32_MAX) {
        if (bpe->merge_ht[idx].pair == pair) return;
        idx = (idx + 1u) & bpe->merge_mask;
    }
    bpe->merge_ht[idx].pair = pair;
    bpe->merge_ht[idx].rank = rank;
    bpe->merge_ht[idx].new_id = new_id;
}

static int trie_insert(TekkenBPE *bpe, const uint8_t *s, uint32_t len, int32_t tok_id) {
    if (len == 0) return 0;
    bpe->added_first[s[0]] = 1;
    int32_t node = 0;
    for (uint32_t i = 0; i < len; i++) {
        uint8_t b = s[i];
        int32_t nxt = bpe->trie[node].child[b];
        if (nxt < 0) {
            if (bpe->trie_count == bpe->trie_cap) {
                int32_t ncap = bpe->trie_cap * 2;
                AddedTrieNode *nt = (AddedTrieNode *)realloc(bpe->trie, (size_t)ncap * sizeof(AddedTrieNode));
                if (!nt) return -1;
                bpe->trie = nt;
                bpe->trie_cap = ncap;
            }
            nxt = bpe->trie_count++;
            for (int c = 0; c < 256; c++) bpe->trie[nxt].child[c] = -1;
            bpe->trie[nxt].tok_id = -1;
            bpe->trie[node].child[b] = nxt;
        }
        node = nxt;
    }
    bpe->trie[node].tok_id = tok_id;
    return 0;
}

static inline int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_json_utf8_str(const uint8_t **pp, const uint8_t *end, uint8_t *dst, uint32_t dst_cap, uint32_t *out_len) {
    const uint8_t *p = *pp;
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    if (p >= end || *p != '"') return -1;
    p++;
    uint32_t n = 0;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') {
            *pp = p;
            *out_len = n;
            return 0;
        }
        if (c != '\\') {
            if (n >= dst_cap) return -1;
            dst[n++] = c;
        } else {
            if (p >= end) return -1;
            uint8_t e = *p++;
            uint8_t out_b = 0;
            if (e == '"' || e == '\\' || e == '/') out_b = e;
            else if (e == 'b') out_b = '\b';
            else if (e == 'f') out_b = '\f';
            else if (e == 'n') out_b = '\n';
            else if (e == 'r') out_b = '\r';
            else if (e == 't') out_b = '\t';
            else if (e == 'u') {
                if ((size_t)(end - p) < 4) return -1;
                int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
                if ((h0 | h1 | h2 | h3) < 0) return -1;
                uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && (size_t)(end - p) >= 6 && p[0] == '\\' && p[1] == 'u') {
                    int l0 = hex_val(p[2]), l1 = hex_val(p[3]), l2 = hex_val(p[4]), l3 = hex_val(p[5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00u && low <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            p += 6;
                        }
                    }
                }
                if (cp < 0x80u) {
                    if (n + 1 > dst_cap) return -1;
                    dst[n++] = (uint8_t)cp;
                } else if (cp < 0x800u) {
                    if (n + 2 > dst_cap) return -1;
                    dst[n++] = (uint8_t)(0xC0u | (cp >> 6));
                    dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu));
                } else if (cp < 0x10000u) {
                    if (n + 3 > dst_cap) return -1;
                    dst[n++] = (uint8_t)(0xE0u | (cp >> 12));
                    dst[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
                    dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu));
                } else {
                    if (n + 4 > dst_cap) return -1;
                    dst[n++] = (uint8_t)(0xF0u | (cp >> 18));
                    dst[n++] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
                    dst[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
                    dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu));
                }
                continue;
            } else {
                return -1;
            }
            if (n >= dst_cap) return -1;
            dst[n++] = out_b;
        }
    }
    return -1;
}

static int bytelevel_utf8_to_raw(const TekkenBPE *bpe, const uint8_t *utf8, uint32_t ulen, uint8_t *raw, uint32_t *rlen) {
    uint32_t i = 0, out = 0;
    while (i < ulen) {
        uint8_t b = utf8[i];
        uint32_t cp;
        if (b < 0x80u) {
            cp = b;
            i += 1;
        } else if ((b & 0xE0u) == 0xC0u && i + 1 < ulen) {
            cp = (((uint32_t)(b & 0x1Fu)) << 6) | (uint32_t)(utf8[i + 1] & 0x3Fu);
            i += 2;
        } else {
            return -1;
        }
        if (cp >= 512u || bpe->cp_to_byte[cp] < 0) return -1;
        raw[out++] = (uint8_t)bpe->cp_to_byte[cp];
    }
    *rlen = out;
    return 0;
}

static void free_tekken_bpe(TekkenBPE *bpe) {
    if (!bpe) return;
    free(bpe->str_arena);
    free(bpe->vocab_ht);
    free(bpe->merge_ht);
    free(bpe->trie);
    free(bpe->is_special_id);
    free(bpe);
}

void *halo_load_tekken_bpe(
    const char *tokenizer_json_path,
    int ignore_merges,
    const uint8_t *added_blob,
    int32_t added_count
) {
    if (!g_uflags_ready) return NULL;
    int fd = open(tokenizer_json_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    const uint8_t *map = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;

    TekkenBPE *bpe = (TekkenBPE *)calloc(1, sizeof(TekkenBPE));
    if (!bpe) { munmap((void *)map, (size_t)st.st_size); return NULL; }
    init_gpt2_byte_map(bpe->cp_to_byte);
    for (int i = 0; i < 256; i++) bpe->byte_id[i] = -1;
    bpe->ignore_merges = ignore_merges;

    int large_tok = (st.st_size > 24 * 1024 * 1024);
    bpe->vocab_mask = large_tok ? ((1u << 19) - 1u) : ((1u << 18) - 1u);
    bpe->vocab_ht = (VocabSlot *)calloc(bpe->vocab_mask + 1u, sizeof(VocabSlot));
    bpe->merge_mask = large_tok ? ((1u << 20) - 1u) : ((1u << 19) - 1u);
    bpe->merge_ht = (MergeSlot *)malloc((size_t)(bpe->merge_mask + 1u) * sizeof(MergeSlot));
    bpe->arena_cap = 4 * 1024 * 1024;
    bpe->str_arena = (uint8_t *)malloc(bpe->arena_cap);
    bpe->trie_cap = 4096;
    bpe->trie = (AddedTrieNode *)malloc((size_t)bpe->trie_cap * sizeof(AddedTrieNode));
    bpe->special_cap = 262144;
    bpe->is_special_id = (uint8_t *)calloc((size_t)bpe->special_cap, 1);

    if (!bpe->vocab_ht || !bpe->merge_ht || !bpe->str_arena || !bpe->trie || !bpe->is_special_id) {
        free_tekken_bpe(bpe);
        munmap((void *)map, (size_t)st.st_size);
        return NULL;
    }
    for (size_t i = 0; i <= bpe->merge_mask; i++) bpe->merge_ht[i].rank = UINT32_MAX;
    for (int c = 0; c < 256; c++) bpe->trie[0].child[c] = -1;
    bpe->trie[0].tok_id = -1;
    bpe->trie_count = 1;

    /* Load added_tokens blob: [int32 id][uint32 len][bytes]... */
    const uint8_t *ap = added_blob;
    int32_t max_id = -1;
    for (int32_t i = 0; i < added_count; i++) {
        int32_t tid = 0;
        uint32_t tlen = 0;
        memcpy(&tid, ap, 4); ap += 4;
        memcpy(&tlen, ap, 4); ap += 4;
        if (tid > max_id) max_id = tid;
        if (tid >= bpe->special_cap) {
            int32_t ncap = tid * 2 + 1024;
            uint8_t *ns = (uint8_t *)realloc(bpe->is_special_id, (size_t)ncap);
            if (!ns) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
            memset(ns + bpe->special_cap, 0, (size_t)(ncap - bpe->special_cap));
            bpe->is_special_id = ns;
            bpe->special_cap = ncap;
        }
        if (tid >= 0) bpe->is_special_id[tid] = 1;
        if (trie_insert(bpe, ap, tlen, tid) != 0) {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
        ap += tlen;
    }

    const uint8_t *end = map + st.st_size;
    /* Locate "model" -> "vocab" */
    const uint8_t *model_p = (const uint8_t *)memmem(map, (size_t)st.st_size, "\"model\"", 7);
    if (!model_p) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
    const uint8_t *vocab_p = (const uint8_t *)memmem(model_p, (size_t)(end - model_p), "\"vocab\"", 7);
    if (!vocab_p) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
    const uint8_t *p = vocab_p + 7;
    while (p < end && *p != '{') p++;
    if (p >= end) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
    p++; /* past '{' */

    uint8_t utf8_tmp[4096], raw_tmp[4096];
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
        if (p < end && *p == '}') { p++; break; }
        uint32_t ulen = 0;
        if (parse_json_utf8_str(&p, end, utf8_tmp, sizeof(utf8_tmp), &ulen) != 0) {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ':')) p++;
        int32_t id = 0;
        if (p >= end || *p < '0' || *p > '9') {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
        while (p < end && *p >= '0' && *p <= '9') {
            id = id * 10 + (*p - '0');
            p++;
        }
        if (id > max_id) max_id = id;
        int is_spec = (id >= 0 && id < bpe->special_cap && bpe->is_special_id[id]);
        uint32_t rlen = 0;
        if (bytelevel_utf8_to_raw(bpe, utf8_tmp, ulen, raw_tmp, &rlen) != 0) {
            if (is_spec) continue;
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
        if (vocab_insert(bpe, raw_tmp, rlen, id, is_spec) != 0) {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
    }

    for (int b = 0; b < 256; b++) {
        if (bpe->byte_id[b] < 0) {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
    }
    bpe->vocab_size = max_id + 1;

    /* Locate "merges" inside "model" */
    const uint8_t *merges_p = (const uint8_t *)memmem(p, (size_t)(end - p), "\"merges\"", 8);
    if (!merges_p) merges_p = (const uint8_t *)memmem(model_p, (size_t)(vocab_p - model_p), "\"merges\"", 8);
    if (!merges_p) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
    p = merges_p + 8;
    while (p < end && *p != '[') p++;
    if (p >= end) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
    p++; /* past '[' */

    uint8_t u_b[2048], raw_a[2048], raw_b[2048], raw_ab[4096];
    uint32_t rank = 0;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
        if (p < end && *p == ']') { p++; break; }
        uint32_t alen = 0, blen = 0;
        if (*p == '[') {
            p++;
            uint32_t ualen = 0, ublen = 0;
            if (parse_json_utf8_str(&p, end, utf8_tmp, sizeof(utf8_tmp), &ualen) != 0) {
                free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL;
            }
            while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
            if (parse_json_utf8_str(&p, end, u_b, sizeof(u_b), &ublen) != 0) {
                free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL;
            }
            while (p < end && *p != ']') p++;
            if (p >= end) { free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
            p++;
            if (bytelevel_utf8_to_raw(bpe, utf8_tmp, ualen, raw_a, &alen) != 0 ||
                bytelevel_utf8_to_raw(bpe, u_b, ublen, raw_b, &blen) != 0) {
                free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL;
            }
        } else if (*p == '"') {
            uint32_t ulen = 0;
            if (parse_json_utf8_str(&p, end, utf8_tmp, sizeof(utf8_tmp), &ulen) != 0) {
                free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL;
            }
            uint32_t sp_pos = UINT32_MAX;
            for (uint32_t k = 0; k < ulen; k++) {
                if (utf8_tmp[k] == ' ') { sp_pos = k; break; }
            }
            if (sp_pos == UINT32_MAX ||
                bytelevel_utf8_to_raw(bpe, utf8_tmp, sp_pos, raw_a, &alen) != 0 ||
                bytelevel_utf8_to_raw(bpe, utf8_tmp + sp_pos + 1, ulen - sp_pos - 1, raw_b, &blen) != 0) {
                free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL;
            }
        } else {
            free_tekken_bpe(bpe);
            munmap((void *)map, (size_t)st.st_size);
            return NULL;
        }
        int32_t id_a = vocab_lookup(bpe, fnv1a32_nz(raw_a, alen), raw_a, alen);
        int32_t id_b = vocab_lookup(bpe, fnv1a32_nz(raw_b, blen), raw_b, blen);
        memcpy(raw_ab, raw_a, alen);
        memcpy(raw_ab + alen, raw_b, blen);
        int32_t id_ab = vocab_lookup(bpe, fnv1a32_nz(raw_ab, alen + blen), raw_ab, alen + blen);
        if (id_a < 0 || id_b < 0 || id_ab < 0) {
            rank++;
            continue;
        }
        merge_insert(bpe, id_a, id_b, rank++, id_ab);
    }

    munmap((void *)map, (size_t)st.st_size);
    return bpe;
}

int32_t halo_bpe_vocab_size(void *handle) {
    return handle ? ((TekkenBPE *)handle)->vocab_size : 0;
}
"""

_C_PART_BPE_ENC = r"""
#include "halo_native_common.h"

/* L2-resident 64-byte cache-line thread-local BPE word cache (8,192 x 64B = 512 KB/thread) */
#define TCACHE_SIZE 8192u
#define TCACHE_MAX_BYTES 28u
#define TCACHE_MAX_IDS 7u

typedef struct {
    uint32_t hash32;
    uint16_t byte_len;
    uint16_t n_ids;
    uint8_t bytes[TCACHE_MAX_BYTES];
    int32_t ids[TCACHE_MAX_IDS];
} WordCacheSlot;

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    uint32_t ver;
    uint32_t rank;
    int32_t new_id;
} BpeSym;

typedef struct {
    uint64_t key; /* (rank << 32) | (uint32_t)left_pos */
    int32_t right_pos;
    int32_t new_id;
    uint32_t left_ver;
    uint32_t right_ver;
} HeapNode;

typedef struct {
    int32_t *ids;
    size_t used;
    size_t cap;
    uint8_t *flags_buf;
    uint32_t *boff_buf;
    size_t cp_cap;
    BpeSym *syms;
    HeapNode *heap;
    size_t sym_cap;
    WordCacheSlot *wcache;
} ThreadScratch;

static inline void emit_id(ThreadScratch *sc, int32_t id) {
    if (__builtin_expect(sc->used == sc->cap, 0)) {
        size_t ncap = sc->cap ? sc->cap * 2 : (1u << 20);
        int32_t *ni = (int32_t *)realloc(sc->ids, ncap * sizeof(int32_t));
        if (!ni) abort();
        sc->ids = ni;
        sc->cap = ncap;
    }
    sc->ids[sc->used++] = id;
}

static inline void heap_push(HeapNode *h, size_t *sz, HeapNode item) {
    size_t i = (*sz)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (h[p].key <= item.key) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

static inline HeapNode heap_pop(HeapNode *h, size_t *sz) {
    HeapNode top = h[0];
    HeapNode last = h[--(*sz)];
    size_t n = *sz, i = 0;
    while (1) {
        size_t l = (i << 1) + 1;
        if (l >= n) break;
        size_t r = l + 1;
        size_t c = (r < n && h[r].key < h[l].key) ? r : l;
        if (last.key <= h[c].key) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = last;
    return top;
}

static void encode_bpe_piece(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *bytes, uint32_t len) {
    if (len == 0) return;
    if (len == 1) {
        emit_id(sc, bpe->byte_id[bytes[0]]);
        return;
    }
    uint32_t h32 = fnv1a32_nz(bytes, len);
    if (bpe->ignore_merges && len <= bpe->max_vocab_len) {
        int32_t wid = vocab_lookup(bpe, h32, bytes, len);
        if (wid >= 0 && !(wid < bpe->special_cap && bpe->is_special_id[wid])) {
            emit_id(sc, wid);
            return;
        }
    }
    WordCacheSlot *slot = NULL;
    if (len <= TCACHE_MAX_BYTES) {
        slot = &sc->wcache[h32 & (TCACHE_SIZE - 1u)];
        if (slot->hash32 == h32 && slot->byte_len == len && memcmp(slot->bytes, bytes, len) == 0) {
            size_t need = sc->used + slot->n_ids;
            if (__builtin_expect(need > sc->cap, 0)) {
                size_t ncap = sc->cap * 2 + slot->n_ids;
                sc->ids = (int32_t *)realloc(sc->ids, ncap * sizeof(int32_t));
                sc->cap = ncap;
            }
            memcpy(sc->ids + sc->used, slot->ids, (size_t)slot->n_ids * sizeof(int32_t));
            sc->used = need;
            return;
        }
    }

    if (len > sc->sym_cap) {
        size_t ncap = (size_t)len * 2 + 256;
        sc->syms = (BpeSym *)realloc(sc->syms, ncap * sizeof(BpeSym));
        sc->heap = (HeapNode *)realloc(sc->heap, ncap * 3 * sizeof(HeapNode));
        sc->sym_cap = ncap;
    }
    BpeSym *syms = sc->syms;
    for (uint32_t i = 0; i < len; i++) {
        syms[i].id = bpe->byte_id[bytes[i]];
        syms[i].prev = (int32_t)i - 1;
        syms[i].next = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        syms[i].ver = 1u;
    }

    if (len <= 64) {
        for (uint32_t i = 0; i + 1 < len; i++) {
            syms[i].rank = merge_lookup(bpe, syms[i].id, syms[i + 1].id, &syms[i].new_id);
        }
        syms[len - 1].rank = UINT32_MAX;
        syms[len - 1].new_id = -1;
        while (1) {
            uint32_t best_rank = UINT32_MAX;
            int32_t best_pos = -1;
            for (int32_t p = 0; p != -1; p = syms[p].next) {
                if (syms[p].rank < best_rank) {
                    best_rank = syms[p].rank;
                    best_pos = p;
                }
            }
            if (best_pos < 0) break;
            int32_t nxt = syms[best_pos].next;
            int32_t nnxt = syms[nxt].next;
            syms[best_pos].id = syms[best_pos].new_id;
            syms[best_pos].next = nnxt;
            if (nnxt != -1) {
                syms[nnxt].prev = best_pos;
                syms[best_pos].rank = merge_lookup(bpe, syms[best_pos].id, syms[nnxt].id, &syms[best_pos].new_id);
            } else {
                syms[best_pos].rank = UINT32_MAX;
            }
            int32_t prv = syms[best_pos].prev;
            if (prv != -1) {
                syms[prv].rank = merge_lookup(bpe, syms[prv].id, syms[best_pos].id, &syms[prv].new_id);
            }
        }
    } else {
        HeapNode *heap = sc->heap;
        size_t hsz = 0;
        for (uint32_t i = 0; i + 1 < len; i++) {
            int32_t nid = -1;
            uint32_t r = merge_lookup(bpe, syms[i].id, syms[i + 1].id, &nid);
            if (r != UINT32_MAX) {
                HeapNode nd = { (((uint64_t)r) << 32) | i, (int32_t)(i + 1), nid, 1u, 1u };
                heap_push(heap, &hsz, nd);
            }
        }
        while (hsz > 0) {
            HeapNode top = heap_pop(heap, &hsz);
            int32_t l = (int32_t)(top.key & 0xFFFFFFFFull);
            int32_t r = top.right_pos;
            if (syms[l].ver != top.left_ver || syms[r].ver != top.right_ver || syms[l].next != r) {
                continue;
            }
            int32_t rr = syms[r].next;
            syms[l].id = top.new_id;
            syms[l].ver++;
            syms[r].ver = 0;
            syms[l].next = rr;
            if (rr != -1) syms[rr].prev = l;

            int32_t ll = syms[l].prev;
            if (ll != -1) {
                int32_t nid = -1;
                uint32_t rk = merge_lookup(bpe, syms[ll].id, syms[l].id, &nid);
                if (rk != UINT32_MAX) {
                    HeapNode nd = { (((uint64_t)rk) << 32) | (uint32_t)ll, l, nid, syms[ll].ver, syms[l].ver };
                    heap_push(heap, &hsz, nd);
                }
            }
            if (rr != -1) {
                int32_t nid = -1;
                uint32_t rk = merge_lookup(bpe, syms[l].id, syms[rr].id, &nid);
                if (rk != UINT32_MAX) {
                    HeapNode nd = { (((uint64_t)rk) << 32) | (uint32_t)l, rr, nid, syms[l].ver, syms[rr].ver };
                    heap_push(heap, &hsz, nd);
                }
            }
        }
    }

    size_t start_used = sc->used;
    for (int32_t p = 0; p != -1; p = syms[p].next) {
        emit_id(sc, syms[p].id);
    }
    size_t emitted = sc->used - start_used;
    if (slot && emitted <= TCACHE_MAX_IDS) {
        slot->hash32 = h32;
        slot->byte_len = (uint16_t)len;
        slot->n_ids = (uint16_t)emitted;
        memcpy(slot->bytes, bytes, len);
        memcpy(slot->ids, sc->ids + start_used, emitted * sizeof(int32_t));
    }
}

static inline int64_t match_ustar_wplus(const uint8_t *fl, int64_t n, int64_t q) {
    int64_t r = q, last_w = -1;
    while (r < n && (fl[r] & F_U)) {
        if (fl[r] & F_W) last_w = r;
        r++;
    }
    if (r < n && (fl[r] & F_W)) {
        r++;
        while (r < n && (fl[r] & F_W)) r++;
        return r;
    }
    return (last_w >= q) ? (last_w + 1) : -1;
}

static inline int64_t match_uplus_wstar(const uint8_t *fl, int64_t n, int64_t q) {
    if (q >= n || !(fl[q] & F_U)) return -1;
    int64_t r = q + 1;
    while (r < n && (fl[r] & F_U)) r++;
    while (r < n && (fl[r] & F_W)) r++;
    return r;
}

static void pretokenize_ascii_segment(
    const TekkenBPE *bpe,
    ThreadScratch *sc,
    const uint8_t *seg,
    uint32_t seg_len
) {
    int64_t ncp = (int64_t)seg_len;
    int64_t pos = 0;
    while (pos < ncp) {
        uint8_t c0 = seg[pos];
        uint8_t f0 = g_uflags[c0];
        int64_t end;

        if ((f0 & F_P) && pos + 1 < ncp && (g_uflags[seg[pos + 1]] & (F_U | F_W))) {
            int64_t r = pos + 1;
            if (g_uflags[seg[r]] & F_W) {
                r++;
                while (r < ncp && (g_uflags[seg[r]] & F_W)) r++;
            } else {
                r++;
                while (r < ncp && (g_uflags[seg[r]] & F_U)) r++;
                while (r < ncp && (g_uflags[seg[r]] & F_W)) r++;
            }
            end = r;
        } else if (f0 & (F_U | F_W)) {
            int64_t r = pos + 1;
            if (f0 & F_W) {
                while (r < ncp && (g_uflags[seg[r]] & F_W)) r++;
            } else {
                while (r < ncp && (g_uflags[seg[r]] & F_U)) r++;
                while (r < ncp && (g_uflags[seg[r]] & F_W)) r++;
            }
            end = r;
        } else if (f0 & F_N) {
            end = pos + 1;
        } else {
            int64_t q = (c0 == ' ') ? (pos + 1) : pos;
            if (q < ncp && (g_uflags[seg[q]] & F_Q)) {
                int64_t r = q + 1;
                while (r < ncp && (g_uflags[seg[r]] & F_Q)) r++;
                while (r < ncp && (g_uflags[seg[r]] & F_CRLF_SLASH)) r++;
                end = r;
            } else if (f0 & F_WS) {
                int64_t r = pos, last_crlf = -1;
                while (r < ncp && (g_uflags[seg[r]] & F_WS)) {
                    if (g_uflags[seg[r]] & F_CRLF) last_crlf = r;
                    r++;
                }
                if (last_crlf >= pos) end = last_crlf + 1;
                else if (r < ncp && (r - pos) >= 2) end = r - 1;
                else end = r;
            } else {
                end = pos + 1;
            }
        }

        encode_bpe_piece(bpe, sc, seg + pos, (uint32_t)(end - pos));
        pos = end;
    }
}

static void pretokenize_and_encode_segment(
    const TekkenBPE *bpe,
    ThreadScratch *sc,
    const uint8_t *seg,
    uint32_t seg_len
) {
    if (seg_len == 0) return;
    /* Fast 8-byte ASCII check: >90% of segments are pure ASCII and need zero scratch buffers */
    {
        uint32_t k = 0;
        uint64_t mask = 0;
        for (; k + 8 <= seg_len; k += 8) {
            uint64_t w;
            memcpy(&w, seg + k, 8);
            mask |= (w & 0x8080808080808080ull);
        }
        uint8_t tail = 0;
        for (; k < seg_len; k++) tail |= seg[k];
        if (mask == 0ull && (tail & 0x80u) == 0u) {
            pretokenize_ascii_segment(bpe, sc, seg, seg_len);
            return;
        }
    }
    if ((size_t)seg_len + 1 > sc->cp_cap) {
        size_t ncap = (size_t)seg_len * 2 + 4096;
        sc->flags_buf = (uint8_t *)realloc(sc->flags_buf, ncap);
        sc->boff_buf = (uint32_t *)realloc(sc->boff_buf, ncap * sizeof(uint32_t));
        sc->cp_cap = ncap;
    }
    uint8_t *fl = sc->flags_buf;
    uint32_t *boff = sc->boff_buf;
    int64_t ncp = 0;
    uint32_t i = 0;
    int all_ascii = 1;
    while (i < seg_len) {
        if (i + 8 <= seg_len) {
            uint64_t w;
            memcpy(&w, seg + i, 8);
            if ((w & 0x8080808080808080ull) == 0ull) {
                if (all_ascii) {
                    fl[ncp + 0] = g_uflags[seg[i + 0]];
                    fl[ncp + 1] = g_uflags[seg[i + 1]];
                    fl[ncp + 2] = g_uflags[seg[i + 2]];
                    fl[ncp + 3] = g_uflags[seg[i + 3]];
                    fl[ncp + 4] = g_uflags[seg[i + 4]];
                    fl[ncp + 5] = g_uflags[seg[i + 5]];
                    fl[ncp + 6] = g_uflags[seg[i + 6]];
                    fl[ncp + 7] = g_uflags[seg[i + 7]];
                    ncp += 8;
                } else {
                    for (uint32_t k = 0; k < 8u; k++) {
                        boff[ncp] = i + k;
                        fl[ncp] = g_uflags[seg[i + k]];
                        ncp++;
                    }
                }
                i += 8;
                continue;
            }
        }
        uint8_t b = seg[i];
        if (__builtin_expect(b < 0x80u, 1)) {
            if (!all_ascii) boff[ncp] = i;
            fl[ncp++] = g_uflags[b];
            i += 1;
            continue;
        }
        if (all_ascii) {
            for (uint32_t z = 0; z < i; z++) boff[z] = z;
            all_ascii = 0;
        }
        boff[ncp] = i;
        uint32_t cp;
        if ((b & 0xE0u) == 0xC0u && i + 1 < seg_len) {
            cp = (((uint32_t)(b & 0x1Fu)) << 6) | (uint32_t)(seg[i + 1] & 0x3Fu);
            i += 2;
        } else if ((b & 0xF0u) == 0xE0u && i + 2 < seg_len) {
            cp = (((uint32_t)(b & 0x0Fu)) << 12) | (((uint32_t)(seg[i + 1] & 0x3Fu)) << 6) |
                 (uint32_t)(seg[i + 2] & 0x3Fu);
            i += 3;
        } else if ((b & 0xF8u) == 0xF0u && i + 3 < seg_len) {
            cp = (((uint32_t)(b & 0x07u)) << 18) | (((uint32_t)(seg[i + 1] & 0x3Fu)) << 12) |
                 (((uint32_t)(seg[i + 2] & 0x3Fu)) << 6) | (uint32_t)(seg[i + 3] & 0x3Fu);
            i += 4;
        } else {
            cp = 0xFFFDu;
            i += 1;
        }
        fl[ncp++] = (cp < 0x110000u) ? g_uflags[cp] : 0u;
    }
    if (!all_ascii) boff[ncp] = seg_len;

    int64_t pos = 0;
    while (pos < ncp) {
        uint8_t f0 = fl[pos];
        int64_t end = -1;

        if ((f0 & F_P) && pos + 1 < ncp && (fl[pos + 1] & (F_U | F_W)) == F_W) {
            int64_t r = pos + 2;
            while (r < ncp && (fl[r] & F_W)) r++;
            end = r;
        } else if ((f0 & (F_U | F_W)) == F_W) {
            int64_t r = pos + 1;
            while (r < ncp && (fl[r] & F_W)) r++;
            end = r;
        } else {
            int can_p1 = (f0 & F_P) && (pos + 1 < ncp) && (fl[pos + 1] & (F_U | F_W));
            int can_p0 = (f0 & (F_U | F_W)) != 0;
            if (can_p1 || can_p0) {
                if (can_p1) end = match_ustar_wplus(fl, ncp, pos + 1);
                if (end < 0 && can_p0) end = match_ustar_wplus(fl, ncp, pos);
                if (end < 0) {
                    if (can_p1) end = match_uplus_wstar(fl, ncp, pos + 1);
                    if (end < 0 && can_p0) end = match_uplus_wstar(fl, ncp, pos);
                }
            }

            if (end < 0 && (f0 & F_N)) {
                end = pos + 1;
            }

            if (end < 0) {
                uint8_t c0 = seg[all_ascii ? (uint32_t)pos : boff[pos]];
                int64_t q = (c0 == ' ') ? (pos + 1) : pos;
                if (q < ncp && (fl[q] & F_Q)) {
                    int64_t r = q + 1;
                    while (r < ncp && (fl[r] & F_Q)) r++;
                    while (r < ncp && (fl[r] & F_CRLF_SLASH)) r++;
                    end = r;
                }
            }

            if (end < 0) {
                if (f0 & F_WS) {
                    int64_t r = pos, last_crlf = -1;
                    while (r < ncp && (fl[r] & F_WS)) {
                        if (fl[r] & F_CRLF) last_crlf = r;
                        r++;
                    }
                    if (last_crlf >= pos) {
                        end = last_crlf + 1;
                    } else if (r < ncp && (r - pos) >= 2) {
                        end = r - 1;
                    } else {
                        end = r;
                    }
                } else {
                    end = pos + 1;
                }
            }
        }

        uint32_t b_start = all_ascii ? (uint32_t)pos : boff[pos];
        uint32_t b_end = all_ascii ? (uint32_t)end : boff[end];
        encode_bpe_piece(bpe, sc, seg + b_start, b_end - b_start);
        pos = end;
    }
}

static void encode_full_document(
    const TekkenBPE *bpe,
    ThreadScratch *sc,
    const uint8_t *txt,
    uint32_t len,
    int append_eos,
    int32_t eos_id,
    int truncate_len /* <= 0 means no truncate */
) {
    size_t doc_start = sc->used;
    if (len > 0) {
        uint32_t seg_start = 0, i = 0;
        while (i < len) {
            if (__builtin_expect(bpe->added_first[txt[i]], 0)) {
                int32_t node = 0, best_id = -1;
                uint32_t best_end = i;
                for (uint32_t j = i; j < len; j++) {
                    int32_t nxt = bpe->trie[node].child[txt[j]];
                    if (nxt < 0) break;
                    node = nxt;
                    if (bpe->trie[node].tok_id >= 0) {
                        best_id = bpe->trie[node].tok_id;
                        best_end = j + 1;
                    }
                }
                if (best_id >= 0) {
                    if (i > seg_start) {
                        pretokenize_and_encode_segment(bpe, sc, txt + seg_start, i - seg_start);
                    }
                    emit_id(sc, best_id);
                    i = best_end;
                    seg_start = i;
                    continue;
                }
            }
            i++;
        }
        if (len > seg_start) {
            pretokenize_and_encode_segment(bpe, sc, txt + seg_start, len - seg_start);
        }
        if (truncate_len > 0) {
            size_t cap = (append_eos && eos_id >= 0) ? (size_t)(truncate_len - 1) : (size_t)truncate_len;
            if (sc->used - doc_start > cap) {
                sc->used = doc_start + cap;
            }
        }
        if (append_eos && eos_id >= 0) {
            emit_id(sc, eos_id);
        }
    }
}

#define DOC_CHUNK 128

typedef struct {
    const TekkenBPE *bpe;
    const int32_t *in_offs32;
    const int64_t *in_offs64;
    int in_is_large;
    const uint8_t *in_data;
    const uint8_t *null_bitmap; /* optional Arrow validity bitmap, NULL if no nulls */
    int64_t bit_offset;
    int32_t num_docs;
    int append_eos;
    int32_t eos_id;
    int truncate_len;

    int32_t next_doc;
    ThreadScratch *scratches;
    int32_t *doc_tid;
    size_t *doc_soff;
    uint32_t *doc_tlen;
    int64_t *doc_out_off;
    int32_t *out_values;
} EncodeJob;

typedef struct {
    EncodeJob *job;
    int tid;
} EncodeWorkerArg;

static void *encode_worker_fn(void *varg) {
    EncodeWorkerArg *wa = (EncodeWorkerArg *)varg;
    EncodeJob *job = wa->job;
    int tid = wa->tid;
    ThreadScratch *sc = &job->scratches[tid];
    sc->cap = (size_t)(job->num_docs / 8 + 4096) * 128u;
    sc->ids = (int32_t *)malloc(sc->cap * sizeof(int32_t));
    sc->cp_cap = 16384;
    sc->flags_buf = (uint8_t *)malloc(sc->cp_cap);
    sc->boff_buf = (uint32_t *)malloc(sc->cp_cap * sizeof(uint32_t));
    sc->sym_cap = 512;
    sc->syms = (BpeSym *)malloc(sc->sym_cap * sizeof(BpeSym));
    sc->heap = (HeapNode *)malloc(sc->sym_cap * 3 * sizeof(HeapNode));
    sc->wcache = (WordCacheSlot *)calloc(TCACHE_SIZE, sizeof(WordCacheSlot));

    while (1) {
        int32_t base = __atomic_fetch_add(&job->next_doc, DOC_CHUNK, __ATOMIC_RELAXED);
        if (base >= job->num_docs) break;
        int32_t limit = base + DOC_CHUNK;
        if (limit > job->num_docs) limit = job->num_docs;
        for (int32_t d = base; d < limit; d++) {
            if (job->null_bitmap) {
                int64_t bit_idx = job->bit_offset + d;
                if (!((job->null_bitmap[bit_idx >> 3] >> (bit_idx & 7)) & 1u)) {
                    job->doc_tid[d] = tid;
                    job->doc_soff[d] = sc->used;
                    job->doc_tlen[d] = 0;
                    continue;
                }
            }
            size_t s0, s1;
            if (job->in_is_large) {
                s0 = (size_t)job->in_offs64[d];
                s1 = (size_t)job->in_offs64[d + 1];
            } else {
                s0 = (size_t)job->in_offs32[d];
                s1 = (size_t)job->in_offs32[d + 1];
            }
            size_t before = sc->used;
            if (s1 > s0) {
                encode_full_document(
                    job->bpe, sc, job->in_data + s0, (uint32_t)(s1 - s0),
                    job->append_eos, job->eos_id, job->truncate_len
                );
            }
            job->doc_tid[d] = tid;
            job->doc_soff[d] = before;
            job->doc_tlen[d] = (uint32_t)(sc->used - before);
        }
    }
    return NULL;
}

static void *encode_copy_worker_fn(void *varg) {
    EncodeWorkerArg *wa = (EncodeWorkerArg *)varg;
    EncodeJob *job = wa->job;
    while (1) {
        int32_t base = __atomic_fetch_add(&job->next_doc, 512, __ATOMIC_RELAXED);
        if (base >= job->num_docs) break;
        int32_t limit = base + 512;
        if (limit > job->num_docs) limit = job->num_docs;
        for (int32_t d = base; d < limit; d++) {
            uint32_t tlen = job->doc_tlen[d];
            if (tlen == 0) continue;
            int64_t dst_off = job->doc_out_off[d];
            const int32_t *src = job->scratches[job->doc_tid[d]].ids + job->doc_soff[d];
            memcpy(job->out_values + dst_off, src, (size_t)tlen * sizeof(int32_t));
        }
    }
    return NULL;
}

int halo_encode_tekken_arrow(
    void *bpe_handle,
    const void *in_offsets,
    int in_is_large,
    const uint8_t *in_data,
    const uint8_t *null_bitmap,
    int64_t bit_offset,
    int32_t num_docs,
    int append_eos,
    int32_t eos_id,
    int truncate_len,
    int build_mask,
    int num_threads,
    void **out_offsets,
    int32_t **out_values,
    int32_t **out_mask,
    int32_t *out_kept_rows,
    int64_t *out_total_tokens,
    int *out_is_large
) {
    if (!bpe_handle || num_docs < 0) return -1;
    int nthreads = num_threads < 1 ? 1 : (num_threads > 64 ? 64 : num_threads);
    if (num_docs > 0 && nthreads > num_docs) nthreads = num_docs;

    EncodeJob job;
    memset(&job, 0, sizeof(job));
    job.bpe = (const TekkenBPE *)bpe_handle;
    if (in_is_large) job.in_offs64 = (const int64_t *)in_offsets;
    else job.in_offs32 = (const int32_t *)in_offsets;
    job.in_is_large = in_is_large;
    job.in_data = in_data;
    job.null_bitmap = null_bitmap;
    job.bit_offset = bit_offset;
    job.num_docs = num_docs;
    job.append_eos = append_eos;
    job.eos_id = eos_id;
    job.truncate_len = truncate_len;

    job.scratches = (ThreadScratch *)calloc((size_t)nthreads, sizeof(ThreadScratch));
    job.doc_tid = (int32_t *)malloc(((size_t)num_docs + 1) * sizeof(int32_t));
    job.doc_soff = (size_t *)malloc(((size_t)num_docs + 1) * sizeof(size_t));
    job.doc_tlen = (uint32_t *)malloc(((size_t)num_docs + 1) * sizeof(uint32_t));
    job.doc_out_off = (int64_t *)malloc(((size_t)num_docs + 1) * sizeof(int64_t));

    pthread_t *tids = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    EncodeWorkerArg *wargs = (EncodeWorkerArg *)malloc((size_t)nthreads * sizeof(EncodeWorkerArg));
    for (int t = 0; t < nthreads; t++) { wargs[t].job = &job; wargs[t].tid = t; }
    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, encode_worker_fn, &wargs[t]);
    if (num_docs > 0) encode_worker_fn(&wargs[0]);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    int32_t kept = 0;
    int64_t total_toks = 0;
    for (int32_t d = 0; d < num_docs; d++) {
        uint32_t tlen = job.doc_tlen[d];
        if (tlen > 0) {
            job.doc_out_off[d] = total_toks;
            total_toks += (int64_t)tlen;
            kept++;
        } else {
            job.doc_out_off[d] = -1;
        }
    }

    int is_large = (total_toks > 0x7FFFFFFFll) ? 1 : 0;
    void *offs_buf = halo_aligned_alloc64((size_t)(kept + 1) * (is_large ? sizeof(int64_t) : sizeof(int32_t)));
    int32_t *vals_buf = (int32_t *)halo_aligned_alloc64((size_t)total_toks * sizeof(int32_t));
    int32_t *mask_buf = build_mask ? (int32_t *)halo_aligned_alloc64((size_t)total_toks * sizeof(int32_t)) : NULL;

    int32_t k = 0;
    int64_t cur = 0;
    if (is_large) {
        int64_t *o64 = (int64_t *)offs_buf;
        for (int32_t d = 0; d < num_docs; d++) {
            if (job.doc_tlen[d] > 0) {
                o64[k++] = cur;
                cur += (int64_t)job.doc_tlen[d];
            }
        }
        o64[k] = cur;
    } else {
        int32_t *o32 = (int32_t *)offs_buf;
        for (int32_t d = 0; d < num_docs; d++) {
            if (job.doc_tlen[d] > 0) {
                o32[k++] = (int32_t)cur;
                cur += (int64_t)job.doc_tlen[d];
            }
        }
        o32[k] = (int32_t)cur;
    }

    job.out_values = vals_buf;
    job.next_doc = 0;
    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, encode_copy_worker_fn, &wargs[t]);
    if (num_docs > 0) encode_copy_worker_fn(&wargs[0]);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    if (build_mask && mask_buf) {
        for (int64_t i = 0; i < total_toks; i++) mask_buf[i] = 1;
    }

    for (int t = 0; t < nthreads; t++) {
        free(job.scratches[t].ids);
        free(job.scratches[t].flags_buf);
        free(job.scratches[t].boff_buf);
        free(job.scratches[t].syms);
        free(job.scratches[t].heap);
        free(job.scratches[t].wcache);
    }
    free(job.scratches);
    free(job.doc_tid);
    free(job.doc_soff);
    free(job.doc_tlen);
    free(job.doc_out_off);
    free(tids);
    free(wargs);

    *out_offsets = offs_buf;
    *out_values = vals_buf;
    if (out_mask) *out_mask = mask_buf;
    *out_kept_rows = kept;
    *out_total_tokens = total_toks;
    *out_is_large = is_large;
    return 0;
}
"""

_C_PART_PACK_BFD = r"""
#include "halo_native_common.h"

/* ---------------- Exact TRL BFD Packer (3-Level 64-ary TZCNT Bitset) ---------------- */

#define BFD_MAX_SEQ 262144

typedef struct {
    int32_t num_bins;
    int32_t total_items;
    int64_t total_tokens;
    int32_t *bin_tok_lens;
    int32_t *bin_item_cnts;
    int64_t *ordered_src_start; /* token offset in input flat values */
    int32_t *ordered_item_len;  /* piece token length */
    int32_t out_bin_base;
    int64_t out_tok_base;
    int32_t out_item_base;
} BfdBatchResult;

typedef struct {
    const int32_t *in_offs32;
    const int64_t *in_offs64;
    int in_offs_large;
    const void *in_vals;
    const void *in_vals2; /* optional second column e.g. labels */
    int val_bytes;        /* 4 for int32, 8 for int64 */
    int val2_bytes;
    int32_t num_docs;
    int32_t batch_rows;   /* 1000 */
    int32_t seq_length;
    int overflow_split;   /* 0 = truncate, 1 = split */

    int32_t num_batches;
    int32_t next_batch;
    BfdBatchResult *batches;

    void *out_vals;
    void *out_vals2;
    int32_t *out_seq_lens;
} BfdJob;

static inline void bitset_add(uint64_t *top, uint64_t *mid, uint64_t *leaf, int32_t space) {
    uint32_t s = (uint32_t)(space - 1);
    uint32_t g2 = s >> 6, b2 = s & 63u;
    uint32_t g1 = s >> 12, b1 = g2 & 63u;
    leaf[g2] |= (1ull << b2);
    mid[g1] |= (1ull << b1);
    *top |= (1ull << g1);
}

static inline void bitset_rem(uint64_t *top, uint64_t *mid, uint64_t *leaf, int32_t space) {
    uint32_t s = (uint32_t)(space - 1);
    uint32_t g2 = s >> 6, b2 = s & 63u;
    uint32_t g1 = s >> 12, b1 = g2 & 63u;
    leaf[g2] &= ~(1ull << b2);
    if (leaf[g2] == 0) {
        mid[g1] &= ~(1ull << b1);
        if (mid[g1] == 0) {
            *top &= ~(1ull << g1);
        }
    }
}

static inline int32_t bitset_search(uint64_t top, const uint64_t *mid, const uint64_t *leaf, int32_t length) {
    uint32_t q = (uint32_t)(length - 1);
    uint32_t g2 = q >> 6, b2 = q & 63u;
    uint64_t m2 = leaf[g2] & (~0ull << b2);
    if (m2) {
        return (int32_t)((g2 << 6) + (uint32_t)__builtin_ctzll(m2) + 1u);
    }
    uint32_t g1 = q >> 12;
    uint32_t b1 = (g2 & 63u) + 1u;
    uint64_t m1 = (b1 < 64u) ? (mid[g1] & (~0ull << b1)) : 0ull;
    if (m1) {
        uint32_t ng2 = (g1 << 6) + (uint32_t)__builtin_ctzll(m1);
        return (int32_t)((ng2 << 6) + (uint32_t)__builtin_ctzll(leaf[ng2]) + 1u);
    }
    uint64_t m0 = top & (~0ull << (g1 + 1u));
    uint32_t ng1 = (uint32_t)__builtin_ctzll(m0);
    uint32_t ng2 = (ng1 << 6) + (uint32_t)__builtin_ctzll(mid[ng1]);
    return (int32_t)((ng2 << 6) + (uint32_t)__builtin_ctzll(leaf[ng2]) + 1u);
}

static void *bfd_pass1_worker(void *arg) {
    BfdJob *job = (BfdJob *)arg;
    int32_t seq_len = job->seq_length;
    uint32_t n_leaf = ((uint32_t)seq_len + 63u) >> 6;
    uint32_t n_mid = (n_leaf + 63u) >> 6;

    uint64_t *leaf = (uint64_t *)malloc(n_leaf * sizeof(uint64_t));
    uint64_t *mid = (uint64_t *)malloc(n_mid * sizeof(uint64_t));
    int32_t *fifo_head = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *fifo_tail = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));
    int32_t *counts = (int32_t *)malloc((size_t)(seq_len + 1) * sizeof(int32_t));

    int32_t cap_items = job->batch_rows * 2 + 64;
    int64_t *item_src = (int64_t *)malloc((size_t)cap_items * sizeof(int64_t));
    int32_t *item_len = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));
    int32_t *sorted_idx = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));
    int32_t *item_next = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));
    int32_t *bin_next_space = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));
    int32_t *bin_head = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));
    int32_t *bin_tail = (int32_t *)malloc((size_t)cap_items * sizeof(int32_t));

    while (1) {
        int32_t b = __atomic_fetch_add(&job->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= job->num_batches) break;
        int32_t d_start = b * job->batch_rows;
        int32_t d_end = d_start + job->batch_rows;
        if (d_end > job->num_docs) d_end = job->num_docs;

        /* Count items first (for overflow_split, long docs expand to ceil(len/seq_len) items) */
        int32_t K = 0;
        for (int32_t d = d_start; d < d_end; d++) {
            int64_t s0 = job->in_offs_large ? job->in_offs64[d] : (int64_t)job->in_offs32[d];
            int64_t s1 = job->in_offs_large ? job->in_offs64[d + 1] : (int64_t)job->in_offs32[d + 1];
            int64_t len = s1 - s0;
            if (len <= 0) continue;
            if (!job->overflow_split) K += 1;
            else K += (int32_t)((len + seq_len - 1) / seq_len);
        }

        BfdBatchResult *res = &job->batches[b];
        if (K == 0) {
            memset(res, 0, sizeof(*res));
            continue;
        }
        if (K > cap_items) {
            cap_items = K * 2;
            item_src = (int64_t *)realloc(item_src, (size_t)cap_items * sizeof(int64_t));
            item_len = (int32_t *)realloc(item_len, (size_t)cap_items * sizeof(int32_t));
            sorted_idx = (int32_t *)realloc(sorted_idx, (size_t)cap_items * sizeof(int32_t));
            item_next = (int32_t *)realloc(item_next, (size_t)cap_items * sizeof(int32_t));
            bin_next_space = (int32_t *)realloc(bin_next_space, (size_t)cap_items * sizeof(int32_t));
            bin_head = (int32_t *)realloc(bin_head, (size_t)cap_items * sizeof(int32_t));
            bin_tail = (int32_t *)realloc(bin_tail, (size_t)cap_items * sizeof(int32_t));
        }

        int32_t idx_cur = 0;
        for (int32_t d = d_start; d < d_end; d++) {
            int64_t s0 = job->in_offs_large ? job->in_offs64[d] : (int64_t)job->in_offs32[d];
            int64_t s1 = job->in_offs_large ? job->in_offs64[d + 1] : (int64_t)job->in_offs32[d + 1];
            int64_t len = s1 - s0;
            if (len <= 0) continue;
            if (!job->overflow_split) {
                item_src[idx_cur] = s0;
                item_len[idx_cur] = (len > seq_len) ? seq_len : (int32_t)len;
                idx_cur++;
            } else {
                int64_t off = s0, rem = len;
                while (rem > 0) {
                    int32_t piece = (rem > seq_len) ? seq_len : (int32_t)rem;
                    item_src[idx_cur] = off;
                    item_len[idx_cur] = piece;
                    idx_cur++;
                    off += piece;
                    rem -= piece;
                }
            }
        }

        /* Stable descending counting sort by item_len */
        memset(counts, 0, (size_t)(seq_len + 1) * sizeof(int32_t));
        for (int32_t i = 0; i < K; i++) counts[item_len[i]]++;
        int32_t acc = 0;
        for (int32_t L = seq_len; L >= 1; L--) {
            int32_t c = counts[L];
            counts[L] = acc;
            acc += c;
        }
        for (int32_t i = 0; i < K; i++) {
            sorted_idx[counts[item_len[i]]++] = i;
        }

        /* Init 3-level bitset and FIFO queues */
        uint64_t top = 0;
        memset(mid, 0, n_mid * sizeof(uint64_t));
        memset(leaf, 0, n_leaf * sizeof(uint64_t));
        for (int32_t s = 0; s <= seq_len; s++) { fifo_head[s] = -1; fifo_tail[s] = -1; }
        bitset_add(&top, mid, leaf, seq_len);

        int32_t num_bins = 0;
        res->bin_tok_lens = (int32_t *)malloc((size_t)K * sizeof(int32_t));
        res->bin_item_cnts = (int32_t *)malloc((size_t)K * sizeof(int32_t));

        for (int32_t si = 0; si < K; si++) {
            int32_t idx = sorted_idx[si];
            int32_t length = item_len[idx];
            int32_t space = bitset_search(top, mid, leaf, length);
            int32_t bin_id;
            if (space < seq_len) {
                bin_id = fifo_head[space];
                int32_t nh = bin_next_space[bin_id];
                fifo_head[space] = nh;
                if (nh < 0) {
                    fifo_tail[space] = -1;
                    bitset_rem(&top, mid, leaf, space);
                }
            } else {
                bin_id = num_bins++;
                bin_head[bin_id] = -1;
                bin_tail[bin_id] = -1;
                res->bin_tok_lens[bin_id] = 0;
                res->bin_item_cnts[bin_id] = 0;
            }

            item_next[idx] = -1;
            if (bin_tail[bin_id] < 0) {
                bin_head[bin_id] = idx;
                bin_tail[bin_id] = idx;
            } else {
                item_next[bin_tail[bin_id]] = idx;
                bin_tail[bin_id] = idx;
            }
            res->bin_tok_lens[bin_id] += length;
            res->bin_item_cnts[bin_id] += 1;

            int32_t new_space = space - length;
            if (new_space > 0) {
                bin_next_space[bin_id] = -1;
                if (fifo_tail[new_space] < 0) {
                    fifo_head[new_space] = bin_id;
                    fifo_tail[new_space] = bin_id;
                    bitset_add(&top, mid, leaf, new_space);
                } else {
                    bin_next_space[fifo_tail[new_space]] = bin_id;
                    fifo_tail[new_space] = bin_id;
                }
            }
        }

        res->num_bins = num_bins;
        res->total_items = K;
        res->ordered_src_start = (int64_t *)malloc((size_t)K * sizeof(int64_t));
        res->ordered_item_len = (int32_t *)malloc((size_t)K * sizeof(int32_t));
        int32_t out_i = 0;
        int64_t tot_tok = 0;
        for (int32_t bi = 0; bi < num_bins; bi++) {
            tot_tok += (int64_t)res->bin_tok_lens[bi];
            for (int32_t it = bin_head[bi]; it >= 0; it = item_next[it]) {
                res->ordered_src_start[out_i] = item_src[it];
                res->ordered_item_len[out_i] = item_len[it];
                out_i++;
            }
        }
        res->total_tokens = tot_tok;
    }

    free(leaf);
    free(mid);
    free(fifo_head);
    free(fifo_tail);
    free(counts);
    free(item_src);
    free(item_len);
    free(sorted_idx);
    free(item_next);
    free(bin_next_space);
    free(bin_head);
    free(bin_tail);
    return NULL;
}

static void *bfd_pass2_worker(void *arg) {
    BfdJob *job = (BfdJob *)arg;
    const uint8_t *src1 = (const uint8_t *)job->in_vals;
    const uint8_t *src2 = (const uint8_t *)job->in_vals2;
    uint8_t *dst1 = (uint8_t *)job->out_vals;
    uint8_t *dst2 = (uint8_t *)job->out_vals2;
    size_t vb1 = (size_t)job->val_bytes;
    size_t vb2 = (size_t)job->val2_bytes;

    while (1) {
        int32_t b = __atomic_fetch_add(&job->next_batch, 1, __ATOMIC_RELAXED);
        if (b >= job->num_batches) break;
        const BfdBatchResult *res = &job->batches[b];
        if (res->num_bins == 0) continue;

        size_t cur_tok = (size_t)res->out_tok_base;
        int32_t cur_item = res->out_item_base;
        for (int32_t i = 0; i < res->total_items; i++) {
            size_t s0 = (size_t)res->ordered_src_start[i];
            int32_t plen = res->ordered_item_len[i];
            memcpy(dst1 + cur_tok * vb1, src1 + s0 * vb1, (size_t)plen * vb1);
            if (src2 && dst2) {
                memcpy(dst2 + cur_tok * vb2, src2 + s0 * vb2, (size_t)plen * vb2);
            }
            job->out_seq_lens[cur_item + i] = plen;
            cur_tok += (size_t)plen;
        }
    }
    return NULL;
}

int halo_pack_bfd_batches(
    const void *in_offsets,
    int in_offs_large,
    const void *in_vals,
    int val_bytes,
    const void *in_vals2,
    int val2_bytes,
    int32_t num_docs,
    int32_t batch_rows,
    int32_t seq_length,
    int overflow_split,
    int num_threads,
    void **out_val_offsets,
    int *out_val_offs_large,
    void **out_vals,
    void **out_vals2,
    int32_t **out_seq_offsets,
    int32_t **out_seq_lens,
    int32_t *out_num_bins,
    int64_t *out_total_tokens,
    int32_t *out_total_items
) {
    if (seq_length < 1 || seq_length > BFD_MAX_SEQ || batch_rows < 1 || num_docs < 0) return -1;
    int32_t num_batches = (num_docs + batch_rows - 1) / batch_rows;
    int nthreads = num_threads < 1 ? 1 : (num_threads > 64 ? 64 : num_threads);
    if (num_batches > 0 && nthreads > num_batches) nthreads = num_batches;
    if (nthreads < 1) nthreads = 1;

    BfdJob job;
    memset(&job, 0, sizeof(job));
    if (in_offs_large) job.in_offs64 = (const int64_t *)in_offsets;
    else job.in_offs32 = (const int32_t *)in_offsets;
    job.in_offs_large = in_offs_large;
    job.in_vals = in_vals;
    job.in_vals2 = in_vals2;
    job.val_bytes = val_bytes;
    job.val2_bytes = val2_bytes;
    job.num_docs = num_docs;
    job.batch_rows = batch_rows;
    job.seq_length = seq_length;
    job.overflow_split = overflow_split;
    job.num_batches = num_batches;
    job.batches = (BfdBatchResult *)calloc((size_t)(num_batches + 1), sizeof(BfdBatchResult));

    pthread_t *tids = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, bfd_pass1_worker, &job);
    if (num_batches > 0) bfd_pass1_worker(&job);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    int32_t total_bins = 0;
    int32_t total_items = 0;
    int64_t total_toks = 0;
    for (int32_t b = 0; b < num_batches; b++) {
        job.batches[b].out_bin_base = total_bins;
        job.batches[b].out_item_base = total_items;
        job.batches[b].out_tok_base = total_toks;
        total_bins += job.batches[b].num_bins;
        total_items += job.batches[b].total_items;
        total_toks += job.batches[b].total_tokens;
    }

    int val_offs_large = (in_offs_large || total_toks > 0x7FFFFFFFll) ? 1 : 0;
    void *val_offs = halo_aligned_alloc64((size_t)(total_bins + 1) * (val_offs_large ? sizeof(int64_t) : sizeof(int32_t)));
    void *vals1 = halo_aligned_alloc64((size_t)total_toks * (size_t)val_bytes);
    void *vals2 = in_vals2 ? halo_aligned_alloc64((size_t)total_toks * (size_t)val2_bytes) : NULL;
    int32_t *seq_offs = (int32_t *)halo_aligned_alloc64((size_t)(total_bins + 1) * sizeof(int32_t));
    int32_t *seq_lens = (int32_t *)halo_aligned_alloc64((size_t)total_items * sizeof(int32_t));

    int32_t bin_cursor = 0;
    int64_t tok_cursor = 0;
    int32_t item_cursor = 0;
    if (val_offs_large) {
        int64_t *vo64 = (int64_t *)val_offs;
        for (int32_t b = 0; b < num_batches; b++) {
            const BfdBatchResult *res = &job.batches[b];
            for (int32_t bi = 0; bi < res->num_bins; bi++) {
                vo64[bin_cursor] = tok_cursor;
                seq_offs[bin_cursor] = item_cursor;
                tok_cursor += (int64_t)res->bin_tok_lens[bi];
                item_cursor += res->bin_item_cnts[bi];
                bin_cursor++;
            }
        }
        vo64[bin_cursor] = tok_cursor;
        seq_offs[bin_cursor] = item_cursor;
    } else {
        int32_t *vo32 = (int32_t *)val_offs;
        for (int32_t b = 0; b < num_batches; b++) {
            const BfdBatchResult *res = &job.batches[b];
            for (int32_t bi = 0; bi < res->num_bins; bi++) {
                vo32[bin_cursor] = (int32_t)tok_cursor;
                seq_offs[bin_cursor] = item_cursor;
                tok_cursor += (int64_t)res->bin_tok_lens[bi];
                item_cursor += res->bin_item_cnts[bi];
                bin_cursor++;
            }
        }
        vo32[bin_cursor] = (int32_t)tok_cursor;
        seq_offs[bin_cursor] = item_cursor;
    }

    job.out_vals = vals1;
    job.out_vals2 = vals2;
    job.out_seq_lens = seq_lens;
    job.next_batch = 0;

    for (int t = 1; t < nthreads; t++) pthread_create(&tids[t], NULL, bfd_pass2_worker, &job);
    if (num_batches > 0) bfd_pass2_worker(&job);
    for (int t = 1; t < nthreads; t++) pthread_join(tids[t], NULL);

    for (int32_t b = 0; b < num_batches; b++) {
        free(job.batches[b].bin_tok_lens);
        free(job.batches[b].bin_item_cnts);
        free(job.batches[b].ordered_src_start);
        free(job.batches[b].ordered_item_len);
    }
    free(job.batches);
    free(tids);

    *out_val_offsets = val_offs;
    *out_val_offs_large = val_offs_large;
    *out_vals = vals1;
    if (out_vals2) *out_vals2 = vals2;
    *out_seq_offsets = seq_offs;
    *out_seq_lens = seq_lens;
    *out_num_bins = total_bins;
    *out_total_tokens = total_toks;
    *out_total_items = total_items;
    return 0;
}
"""


class _CBufferOwner:
    """Zero-copy Arrow foreign-buffer lifetime holder freeing C heap memory on GC."""

    __slots__ = ("_free_fn", "_ptr")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self) -> None:
        if self._ptr:
            self._free_fn(ctypes.c_void_p(self._ptr))
            self._ptr = 0


def _foreign_pa_buffer(ptr_val: int | None, nbytes: int, lib: ctypes.CDLL) -> pa.Buffer:
    """Wrap a 64-byte-aligned C allocation in a PyArrow zero-copy foreign buffer."""
    addr = int(ptr_val or 0)
    owner = _CBufferOwner(addr, lib.halo_free)
    return pa.foreign_buffer(addr, nbytes, base=owner)


def _cpu_arch_flags() -> list[str]:
    """Select fast x86-64 BMI2/AVX2 ISA flags when supported by the host CPU."""
    flags = ["-pthread", "-fPIC"]
    if platform.machine() == "x86_64":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            if "avx2" in text and "bmi2" in text:
                flags.extend(["-mavx2", "-mbmi", "-mbmi2", "-mpopcnt"])
    return flags


def load_native_lib() -> ctypes.CDLL | None:
    """Compile the 4 C99 units in parallel into $TMPDIR and load once per process."""
    if "lib" in _native_state:
        return _native_state["lib"]

    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        _native_state["lib"] = None
        return None

    build_dir = Path(tempfile.mkdtemp(prefix="halo-native-prep-"))
    (build_dir / "halo_native_common.h").write_text(_C_COMMON_H, encoding="utf-8")
    units = (
        ("part_parquet", _C_PART_PARQUET, "-O1"),
        ("part_bpe_load", _C_PART_BPE_LOAD, "-O1"),
        ("part_bpe_enc", _C_PART_BPE_ENC, "-O2"),
        ("part_pack_bfd", _C_PART_PACK_BFD, "-O2"),
    )
    arch_flags = _cpu_arch_flags()
    allowed_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    max_jobs = max(1, min(len(units), allowed_cpus))

    obj_paths: list[str] = []
    active: list[subprocess.Popen[bytes]] = []
    failed_err = ""
    for stem, src, opt_flag in units:
        c_path = build_dir / f"{stem}.c"
        o_path = build_dir / f"{stem}.o"
        c_path.write_text(src, encoding="utf-8")
        obj_paths.append(str(o_path))
        if len(active) >= max_jobs:
            done_p = active.pop(0)
            _, err_b = done_p.communicate()
            if done_p.returncode != 0 and not failed_err:
                failed_err = err_b.decode("utf-8", errors="replace")
        active.append(
            subprocess.Popen(
                [compiler, opt_flag, *arch_flags, f"-I{build_dir}", "-c", str(c_path), "-o", str(o_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        )
    for done_p in active:
        _, err_b = done_p.communicate()
        if done_p.returncode != 0 and not failed_err:
            failed_err = err_b.decode("utf-8", errors="replace")

    if failed_err:
        logger.debug("Native C99 unit compile failed, using Python/Arrow fallback: %s", failed_err)
        shutil.rmtree(build_dir, ignore_errors=True)
        _native_state["lib"] = None
        return None

    so_path = build_dir / "native_bpe_pack.so"
    link_proc = subprocess.run(
        [compiler, "-pthread", "-shared", *obj_paths, "-o", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if link_proc.returncode != 0:
        logger.debug("Native C99 link failed, using Python/Arrow fallback: %s", link_proc.stderr)
        shutil.rmtree(build_dir, ignore_errors=True)
        _native_state["lib"] = None
        return None

    lib = ctypes.CDLL(str(so_path))
    shutil.rmtree(build_dir, ignore_errors=True)
    lib.halo_free.argtypes = [ctypes.c_void_p]
    lib.halo_free.restype = None

    lib.halo_set_unicode_cats.argtypes = [ctypes.c_char_p]
    lib.halo_set_unicode_cats.restype = None

    lib.halo_read_parquet_strings.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.halo_read_parquet_strings.restype = ctypes.c_int

    lib.halo_load_tekken_bpe.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int32,
    ]
    lib.halo_load_tekken_bpe.restype = ctypes.c_void_p

    lib.halo_bpe_vocab_size.argtypes = [ctypes.c_void_p]
    lib.halo_bpe_vocab_size.restype = ctypes.c_int32

    lib.halo_encode_tekken_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.halo_encode_tekken_arrow.restype = ctypes.c_int

    lib.halo_pack_bfd_batches.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.halo_pack_bfd_batches.restype = ctypes.c_int

    cats_bytes = tekken_unicode_categories()
    lib.halo_set_unicode_cats(cats_bytes)
    _native_state["cats_ref"] = cats_bytes
    _native_state["lib"] = lib
    return lib


def read_local_parquet_table_fast(path: str, num_threads: int) -> pa.Table:
    """Read a local Parquet file using 16-pthread Snappy page decoding on single-group string tables."""
    pf = pq.ParquetFile(path, memory_map=True)
    md = pf.metadata
    lib = load_native_lib()
    if lib is not None and md.num_row_groups == 1 and md.num_columns > 0:
        rg = md.row_group(0)
        schema = pf.schema
        arrow_schema = pf.schema_arrow
        can_fast = True
        col_specs: list[tuple[str, pa.DataType, int, int, int, bool, int]] = []
        for idx in range(rg.num_columns):
            col_meta = rg.column(idx)
            col_schema = schema.column(idx)
            arrow_field = arrow_schema.field(idx)
            if (
                col_meta.physical_type != "BYTE_ARRAY"
                or col_meta.compression not in ("SNAPPY", "UNCOMPRESSED")
                or col_schema.max_repetition_level != 0
                or col_schema.max_definition_level not in (0, 1)
                or not (pa.types.is_string(arrow_field.type) or pa.types.is_large_string(arrow_field.type))
            ):
                can_fast = False
                break
            start_off = (
                col_meta.dictionary_page_offset
                if col_meta.has_dictionary_page and col_meta.dictionary_page_offset is not None
                else col_meta.data_page_offset
            )
            col_specs.append(
                (
                    arrow_field.name,
                    arrow_field.type,
                    int(start_off),
                    int(col_meta.total_compressed_size),
                    int(col_meta.num_values),
                    col_meta.compression == "SNAPPY",
                    int(col_schema.max_definition_level),
                )
            )
        if can_fast:
            arrays: list[pa.Array] = []
            names: list[str] = []
            path_bytes = os.fsencode(path)
            decoded_all = True
            for name, arrow_type, start_off, comp_sz, nrows, is_snappy, max_def in col_specs:
                out_offs = ctypes.c_void_p()
                out_data = ctypes.c_void_p()
                out_tot = ctypes.c_int64()
                out_large = ctypes.c_int()
                rc = lib.halo_read_parquet_strings(
                    path_bytes,
                    start_off,
                    comp_sz,
                    nrows,
                    1 if is_snappy else 0,
                    max_def,
                    max(1, num_threads),
                    ctypes.byref(out_offs),
                    ctypes.byref(out_data),
                    ctypes.byref(out_tot),
                    ctypes.byref(out_large),
                )
                if rc != 0:
                    decoded_all = False
                    break
                offs_nbytes = (nrows + 1) * (8 if out_large.value else 4)
                offs_buf = _foreign_pa_buffer(out_offs.value, offs_nbytes, lib)
                data_buf = _foreign_pa_buffer(out_data.value, int(out_tot.value), lib)
                arr_type = pa.large_string() if out_large.value else pa.string()
                arr = pa.Array.from_buffers(arr_type, nrows, [None, offs_buf, data_buf])
                if arr_type != arrow_type:
                    arr = arr.cast(arrow_type)
                arrays.append(arr)
                names.append(name)
            if decoded_all:
                return pa.Table.from_arrays(arrays, names=names)

    return pq.read_table(path, memory_map=True, use_threads=True)


def fast_parquet_file_fingerprint(path: str, table: pa.Table) -> str | None:
    """Compute a fast 16-hex dataset fingerprint on multi-MB local Parquet files without re-serializing Arrow RAM."""
    try:
        st = os.stat(path)
        if st.st_size <= 2_097_152:
            return None
        sha = hashlib.md5()
        sha.update(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{table.num_rows}|{table.schema}".encode())
        with open(path, "rb") as fh:
            sha.update(fh.read(65536))
            fh.seek(max(0, st.st_size - 65536))
            sha.update(fh.read(65536))
        return sha.hexdigest()[:16]
    except OSError:
        return None


def parse_tokenizer_json_header(tokenizer_json_path: str) -> dict[str, Any] | None:
    """Parse the non-vocab header of a HuggingFace tokenizer.json file in <1 ms."""
    try:
        with open(tokenizer_json_path, "rb") as fh:
            raw = fh.read(1048576)
        m_idx = raw.find(b'"model"')
        idx = raw.find(b'"vocab"', m_idx if m_idx >= 0 else 0)
        if idx > 0:
            for suffix in (b'"vocab":{}}}', b'"vocab":{}}'):
                try:
                    return json.loads(raw[:idx] + suffix)
                except ValueError:
                    continue
        full = Path(tokenizer_json_path).read_bytes()
        fm_idx = full.find(b'"model"')
        v_idx = full.find(b'"vocab"', fm_idx if fm_idx >= 0 else 0)
        if v_idx > 0:
            for suffix in (b'"vocab":{}}}', b'"vocab":{}}'):
                try:
                    return json.loads(full[:v_idx] + suffix)
                except ValueError:
                    continue
        return json.loads(full)
    except Exception:
        return None


def fast_tokenizer_vocab_len(tokenizer_json_path: str, added_tokens: list[dict[str, Any]]) -> int | None:
    """Resolve exact len(tokenizer) from tokenizer.json without constructing 1,000 Python AddedTokens."""
    try:
        size = os.path.getsize(tokenizer_json_path)
        max_added = max((int(t["id"]) for t in added_tokens if "id" in t), default=-1)
        if size <= 1_048_576:
            data = json.loads(Path(tokenizer_json_path).read_bytes())
            vocab = data.get("model", {}).get("vocab", {})
            max_vocab = max((int(v) for v in vocab.values()), default=-1)
            return max(len(vocab), max_vocab + 1, max_added + 1)
        with open(tokenizer_json_path, "rb") as fh:
            raw = fh.read()
        mod_idx = raw.find(b'"model"')
        v_idx = raw.find(b'"vocab"', mod_idx if mod_idx >= 0 else 0)
        if v_idx < 0:
            return None
        m_match = re.search(rb'"merges"\s*:\s*\[', raw[v_idx:])
        if m_match is None:
            return None
        m_idx = v_idx + m_match.start()
        # Scan backwards from the merges key to read the final vocabulary entry ID.
        pos = raw.rfind(b"}", v_idx, m_idx)
        if pos <= 0:
            return None
        p = pos - 1
        while p > 0 and raw[p] in b" \t\r\n":
            p -= 1
        end_num = p + 1
        while p > 0 and 48 <= raw[p] <= 57:
            p -= 1
        if p + 1 == end_num:
            return None
        last_id = int(raw[p + 1 : end_num])
        return max(last_id + 1, max_added + 1)
    except Exception:
        return None


def _is_supported_tekken_header(header: dict[str, Any]) -> bool:
    """Verify exact Tekken Sequence([Split(TEKKEN_REGEX, Isolated), ByteLevel]) + BPE schema."""
    if header.get("normalizer") is not None:
        return False
    pre = header.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return False
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        return False
    sp, bl = steps[0], steps[1]
    if (
        not isinstance(sp, dict)
        or sp.get("type") != "Split"
        or sp.get("behavior") != "Isolated"
        or sp.get("invert") is not False
        or (sp.get("pattern") or {}).get("Regex") != TEKKEN_REGEX
    ):
        return False
    if (
        not isinstance(bl, dict)
        or bl.get("type") != "ByteLevel"
        or bl.get("add_prefix_space") is not False
        or bl.get("use_regex") is not False
    ):
        return False
    model = header.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        return False
    if model.get("byte_fallback") is True:
        return False
    if model.get("continuing_subword_prefix") not in (None, "") or model.get("end_of_word_suffix") not in (None, ""):
        return False
    for tok in header.get("added_tokens") or []:
        if tok.get("lstrip") or tok.get("rstrip") or tok.get("single_word"):
            return False
    return True


def resolve_tekken_bpe_handle(tokenizer_json_path: str) -> ctypes.c_void_p | None:
    """Return a cached C99 TekkenBPE handle when tokenizer_json_path uses the exact Tekken BPE layout."""
    lib = load_native_lib()
    if lib is None or not os.path.isfile(tokenizer_json_path):
        return None
    st = os.stat(tokenizer_json_path)
    key = (os.path.abspath(tokenizer_json_path), st.st_size, st.st_mtime_ns)
    if key in _bpe_handles:
        return _bpe_handles[key]

    header = parse_tokenizer_json_header(tokenizer_json_path)
    if header is None or not _is_supported_tekken_header(header):
        return None

    added = header.get("added_tokens") or []
    blob_parts: list[bytes] = []
    for item in added:
        content = str(item["content"]).encode("utf-8")
        tid = int(item["id"])
        blob_parts.append(tid.to_bytes(4, "little", signed=True))
        blob_parts.append(len(content).to_bytes(4, "little", signed=False))
        blob_parts.append(content)
    blob = b"".join(blob_parts)
    ignore_merges = 1 if (header.get("model") or {}).get("ignore_merges") else 0

    handle = lib.halo_load_tekken_bpe(
        os.fsencode(tokenizer_json_path),
        ignore_merges,
        blob,
        len(added),
    )
    if not handle:
        return None
    c_handle = ctypes.c_void_p(handle)
    _bpe_handles[key] = c_handle
    return c_handle


def encode_tekken_column_to_arrow(
    column: pa.ChunkedArray,
    tokenizer_json_path: str,
    *,
    append_eos: bool,
    eos_id: int | None,
    truncate_max_length: int | None,
    include_attention_mask: bool,
    num_threads: int,
) -> tuple[pa.Table, int] | None:
    """Tokenize an Arrow string column directly to an int32 ListArray Table via 16 C99 pthreads."""
    lib = load_native_lib()
    handle = resolve_tekken_bpe_handle(tokenizer_json_path) if lib is not None else None
    if lib is None or handle is None:
        return None

    arr = column.combine_chunks()
    if not (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)):
        return None
    is_in_large = 1 if pa.types.is_large_string(arr.type) else 0
    num_docs = len(arr)
    buffers = arr.buffers()
    valid_buf, offs_buf, data_buf = buffers[0], buffers[1], buffers[2]
    # Account for non-zero array offset on sliced Arrow arrays
    elem_off = arr.offset
    offs_elem_bytes = 8 if is_in_large else 4
    offs_addr = int(offs_buf.address) + elem_off * offs_elem_bytes if offs_buf is not None else 0
    data_addr = int(data_buf.address) if data_buf is not None else 0
    valid_addr = int(valid_buf.address) if (valid_buf is not None and arr.null_count > 0) else 0

    out_offs = ctypes.c_void_p()
    out_vals = ctypes.c_void_p()
    out_mask = ctypes.c_void_p()
    out_kept = ctypes.c_int32()
    out_tot = ctypes.c_int64()
    out_large = ctypes.c_int()

    rc = lib.halo_encode_tekken_arrow(
        handle,
        ctypes.c_void_p(offs_addr),
        is_in_large,
        ctypes.c_void_p(data_addr),
        ctypes.c_void_p(valid_addr) if valid_addr else None,
        int(elem_off),
        num_docs,
        1 if (append_eos and eos_id is not None) else 0,
        int(eos_id) if eos_id is not None else -1,
        int(truncate_max_length) if truncate_max_length is not None else 0,
        1 if include_attention_mask else 0,
        max(1, num_threads),
        ctypes.byref(out_offs),
        ctypes.byref(out_vals),
        ctypes.byref(out_mask),
        ctypes.byref(out_kept),
        ctypes.byref(out_tot),
        ctypes.byref(out_large),
    )
    if rc != 0:
        return None

    kept = int(out_kept.value)
    tot = int(out_tot.value)
    is_out_large = bool(out_large.value)
    offs_pa = _foreign_pa_buffer(out_offs.value, (kept + 1) * (8 if is_out_large else 4), lib)
    vals_pa = _foreign_pa_buffer(out_vals.value, tot * 4, lib)
    val_arr = pa.Array.from_buffers(pa.int32(), tot, [None, vals_pa])
    off_arr = pa.Array.from_buffers(pa.int64() if is_out_large else pa.int32(), kept + 1, [None, offs_pa])
    list_cls = pa.LargeListArray if is_out_large else pa.ListArray
    ids_col = list_cls.from_arrays(off_arr, val_arr)

    if include_attention_mask:
        mask_pa = _foreign_pa_buffer(out_mask.value, tot * 4, lib)
        mask_val_arr = pa.Array.from_buffers(pa.int32(), tot, [None, mask_pa])
        mask_col = list_cls.from_arrays(off_arr, mask_val_arr)
        return pa.Table.from_arrays([ids_col, mask_col], names=["input_ids", "attention_mask"]), kept

    return pa.Table.from_arrays([ids_col], names=["input_ids"]), kept


def _extract_flat_int_list_column(col: pa.ChunkedArray) -> tuple[pa.Array, pa.Array, int, bool] | None:
    """Normalize a 1-chunk non-null integer ListArray or LargeListArray to flat buffers."""
    arr = col.combine_chunks()
    if arr.null_count > 0:
        return None
    if not (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type)):
        return None
    vtype = arr.type.value_type
    if vtype == pa.int32():
        vbytes = 4
    elif vtype == pa.int64():
        vbytes = 8
    else:
        return None
    if arr.values.null_count > 0:
        return None
    is_large = pa.types.is_large_list(arr.type)
    # Offsets index directly into the underlying values buffer even when the list array is sliced.
    return arr.offsets, arr.values, vbytes, is_large


def pack_bfd_table_fast(
    table: pa.Table,
    seq_length: int,
    *,
    batch_rows: int,
    overflow_split: bool,
    num_threads: int,
) -> pa.Table | None:
    """Pack a 1- or 2-column integer-list Arrow Table in 1,000-row batches via C99 64-ary TZCNT BFD."""
    if seq_length < 1 or seq_length > 262144 or table.num_columns not in (1, 2):
        return None
    lib = load_native_lib()
    if lib is None:
        return None

    col0 = _extract_flat_int_list_column(table.column(0))
    if col0 is None:
        return None
    offs0, vals0, vb0, large0 = col0
    vtype0 = table.column(0).type.value_type

    vals1 = None
    vb1 = 0
    vtype1 = None
    if table.num_columns == 2:
        col1 = _extract_flat_int_list_column(table.column(1))
        if col1 is None:
            return None
        offs1, vals1, vb1, large1 = col1
        vtype1 = table.column(1).type.value_type
        if large1 != large0 or not offs0.equals(offs1):
            return None

    num_docs = len(offs0) - 1
    offs_addr = int(offs0.buffers()[1].address) + offs0.offset * (8 if large0 else 4)
    vals0_buf = vals0.buffers()[1]
    vals0_addr = int(vals0_buf.address) + vals0.offset * vb0 if (len(vals0) > 0 and vals0_buf is not None) else 0
    vals1_buf = vals1.buffers()[1] if vals1 is not None else None
    vals1_addr = (
        int(vals1_buf.address) + vals1.offset * vb1
        if (vals1 is not None and len(vals1) > 0 and vals1_buf is not None)
        else 0
    )

    out_voffs = ctypes.c_void_p()
    out_vlarge = ctypes.c_int()
    out_v1 = ctypes.c_void_p()
    out_v2 = ctypes.c_void_p()
    out_soffs = ctypes.c_void_p()
    out_slens = ctypes.c_void_p()
    out_nbins = ctypes.c_int32()
    out_ntoks = ctypes.c_int64()
    out_nitems = ctypes.c_int32()

    rc = lib.halo_pack_bfd_batches(
        ctypes.c_void_p(offs_addr),
        1 if large0 else 0,
        ctypes.c_void_p(vals0_addr),
        vb0,
        ctypes.c_void_p(vals1_addr) if table.num_columns == 2 else None,
        vb1,
        num_docs,
        batch_rows,
        seq_length,
        1 if overflow_split else 0,
        max(1, num_threads),
        ctypes.byref(out_voffs),
        ctypes.byref(out_vlarge),
        ctypes.byref(out_v1),
        ctypes.byref(out_v2),
        ctypes.byref(out_soffs),
        ctypes.byref(out_slens),
        ctypes.byref(out_nbins),
        ctypes.byref(out_ntoks),
        ctypes.byref(out_nitems),
    )
    if rc != 0:
        return None

    nbins = int(out_nbins.value)
    ntoks = int(out_ntoks.value)
    nitems = int(out_nitems.value)
    is_vlarge = bool(out_vlarge.value)

    voffs_pa = _foreign_pa_buffer(out_voffs.value, (nbins + 1) * (8 if is_vlarge else 4), lib)
    voffs_arr = pa.Array.from_buffers(pa.int64() if is_vlarge else pa.int32(), nbins + 1, [None, voffs_pa])
    list_cls = pa.LargeListArray if is_vlarge else pa.ListArray

    v1_pa = _foreign_pa_buffer(out_v1.value, ntoks * vb0, lib)
    v1_arr = pa.Array.from_buffers(vtype0, ntoks, [None, v1_pa])
    out_cols: list[pa.Array] = [list_cls.from_arrays(voffs_arr, v1_arr)]

    if table.num_columns == 2 and vtype1 is not None:
        v2_pa = _foreign_pa_buffer(out_v2.value, ntoks * vb1, lib)
        v2_arr = pa.Array.from_buffers(vtype1, ntoks, [None, v2_pa])
        out_cols.append(list_cls.from_arrays(voffs_arr, v2_arr))

    soffs_pa = _foreign_pa_buffer(out_soffs.value, (nbins + 1) * 4, lib)
    slens_pa = _foreign_pa_buffer(out_slens.value, nitems * 4, lib)
    if nbins == 0:
        return None
    soffs_arr = pa.Array.from_buffers(pa.int32(), nbins + 1, [None, soffs_pa])
    slens_arr = pa.Array.from_buffers(pa.int32(), nitems, [None, slens_pa])
    out_cols.append(pa.ListArray.from_arrays(soffs_arr, slens_arr))

    return pa.Table.from_arrays(out_cols, names=[*table.column_names, "seq_lengths"])


def _encode_text_slice(
    backend_tokenizer: Any,
    texts: list[str],
    cap: int | None,
    add_eos: bool,
    eos_id: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a slice of valid texts through Rust GIL-free single-document encode without Rayon oversubscription."""
    flat_parts: list[list[int]] = []
    lengths: list[int] = []
    for text in texts:
        ids = backend_tokenizer.encode(text, add_special_tokens=False).ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos and eos_id is not None:
            ids = [*ids, eos_id]
        elif not ids:
            continue
        flat_parts.append(ids)
        lengths.append(len(ids))
    if not lengths:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    out_vals = np.fromiter((tok for row in flat_parts for tok in row), dtype=np.int32, count=sum(lengths))
    return out_vals, np.asarray(lengths, dtype=np.int32)


def encode_fast_backend_column_to_arrow(
    column: pa.ChunkedArray,
    backend_tokenizer: Any,
    *,
    append_eos: bool,
    eos_id: int | None,
    truncate_max_length: int | None,
    include_attention_mask: bool,
    num_threads: int = 1,
) -> tuple[pa.Table, int]:
    """Bounded-thread Arrow-to-Rust encoder fallback for non-Tekken fast tokenizers."""
    texts = column.to_pylist()
    valid_texts = [t for t in texts if isinstance(t, str) and t]

    if not valid_texts:
        empty_i32 = pa.array([], type=pa.int32())
        offs0 = pa.array([0], type=pa.int32())
        ids_col = pa.ListArray.from_arrays(offs0, empty_i32)
        if include_attention_mask:
            return pa.Table.from_arrays([ids_col, ids_col], names=["input_ids", "attention_mask"]), 0
        return pa.Table.from_arrays([ids_col], names=["input_ids"]), 0

    add_eos = append_eos and eos_id is not None
    cap = (truncate_max_length - 1 if add_eos else truncate_max_length) if truncate_max_length is not None else None

    workers = max(1, min(num_threads, len(valid_texts), 64))
    if workers <= 1 or len(valid_texts) < 64:
        flat_vals, lengths_arr = _encode_text_slice(backend_tokenizer, valid_texts, cap, add_eos, eos_id)
    else:
        step = (len(valid_texts) + workers - 1) // workers
        slices = [valid_texts[i : i + step] for i in range(0, len(valid_texts), step)]
        with ThreadPoolExecutor(max_workers=len(slices)) as pool:
            results = list(pool.map(lambda s: _encode_text_slice(backend_tokenizer, s, cap, add_eos, eos_id), slices))
        non_empty_vals = [v for v, ln in results if len(ln) > 0]
        non_empty_lens = [ln for _, ln in results if len(ln) > 0]
        flat_vals = np.concatenate(non_empty_vals) if non_empty_vals else np.empty(0, dtype=np.int32)
        lengths_arr = np.concatenate(non_empty_lens) if non_empty_lens else np.empty(0, dtype=np.int32)

    kept = int(lengths_arr.shape[0])
    if kept == 0:
        empty_i32 = pa.array([], type=pa.int32())
        offs0 = pa.array([0], type=pa.int32())
        ids_col = pa.ListArray.from_arrays(offs0, empty_i32)
        if include_attention_mask:
            return pa.Table.from_arrays([ids_col, ids_col], names=["input_ids", "attention_mask"]), 0
        return pa.Table.from_arrays([ids_col], names=["input_ids"]), 0

    total_toks = int(flat_vals.shape[0])
    use_large = total_toks > 0x7FFFFFFF
    offs_np = np.empty(kept + 1, dtype=np.int64 if use_large else np.int32)
    offs_np[0] = 0
    np.cumsum(lengths_arr, out=offs_np[1:])
    list_cls = pa.LargeListArray if use_large else pa.ListArray
    offs_pa = pa.array(offs_np)
    ids_col = list_cls.from_arrays(offs_pa, pa.array(flat_vals, type=pa.int32()))
    if include_attention_mask:
        mask_col = list_cls.from_arrays(offs_pa, pa.array(np.ones(total_toks, dtype=np.int32), type=pa.int32()))
        return pa.Table.from_arrays([ids_col, mask_col], names=["input_ids", "attention_mask"]), kept
    return pa.Table.from_arrays([ids_col], names=["input_ids"]), kept
