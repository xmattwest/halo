"""Multi-threaded C99 Tekken ByteLevel BPE loader, SIMD pre-tokenizer, and L1/L2 WordCache encoder."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa

from halo.data.pipeline.native_compile import foreign_pa_buffer, load_compiled_c_lib
from halo.hardware import available_cpu_count

TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_bpe_handles: dict[tuple[str, int, int], ctypes.c_void_p] = {}

_C_BPE_VOCAB = r"""
#include "halo_native.h"
uint8_t g_uflags[0x110000];
int g_uflags_ready = 0;
HALO_EXPORT void halo_set_unicode_cats(const uint8_t *cats) {
    static const uint8_t lut[8] = { F_P | F_Q, F_WS | F_P, F_WS | F_CRLF | F_CRLF_SLASH, F_U, F_W, F_U | F_W, F_U | F_W | F_P | F_Q, F_N };
    for (uint32_t cp = 0; cp < 0x110000u; cp++) g_uflags[cp] = lut[cats[cp] & 7u]; g_uflags[(uint32_t)'/'] |= F_CRLF_SLASH;
    g_uflags_ready = 1; }
static void init_gpt2_byte_map(int16_t cp_to_byte[512]) { for (int i = 0; i < 512; i++) cp_to_byte[i] = -1;
    for (int b = 0, n = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) cp_to_byte[b] = (int16_t)b;
        else cp_to_byte[256 + n++] = (int16_t)b; } }
static int vocab_insert(TekkenBPE *bpe, const uint8_t *bytes, uint32_t len, int32_t id, int is_special) {
    if (len > 65535u) return -1; if (bpe->arena_used + len > bpe->arena_cap) { size_t ncap = bpe->arena_cap * 2u + len + 4096u;
        uint8_t *na = (uint8_t *)realloc(bpe->str_arena, ncap); if (!na) return -1; bpe->str_arena = na; bpe->arena_cap = ncap;
    } uint32_t off = (uint32_t)bpe->arena_used; if (len > 0) memcpy(bpe->str_arena + off, bytes, len); bpe->arena_used += len;
    if (!is_special && len > bpe->max_vocab_len) bpe->max_vocab_len = len;
    if (!is_special && len == 1u) bpe->byte_id[bytes[0]] = id;
    uint32_t h32 = halo_hash_bytes(bytes, len), idx = h32 & bpe->vocab_mask; while (bpe->vocab_ht[idx].hash32 != 0u) {
        if (bpe->vocab_ht[idx].hash32 == h32 && bpe->vocab_ht[idx].len == (uint16_t)len && vocab_slot_matches(bpe, &bpe->vocab_ht[idx], bytes, len)) {
            int32_t cur_id = bpe->vocab_ht[idx].id;
            if (!is_special || (cur_id >= 0 && cur_id < bpe->special_cap && bpe->is_special_id[cur_id])) bpe->vocab_ht[idx].id = id;
            return 0; } idx = (idx + 1u) & bpe->vocab_mask; } VocabSlot *s = &bpe->vocab_ht[idx];
    s->hash32 = h32; s->str_off = off; s->len = (uint16_t)len;
    s->inline2[0] = (len >= 1u) ? bytes[0] : 0u; s->inline2[1] = (len >= 2u) ? bytes[1] : 0u; s->id = id; return 0; }
static int trie_insert(TekkenBPE *bpe, const uint8_t *s, uint32_t len, int32_t tok_id) { if (len == 0u) return 0;
    uint8_t b0 = s[0]; if (!bpe->added_first[b0]) { bpe->added_first[b0] = 1u;
        if (b0 < 128u && bpe->n_added_starters < 4) bpe->added_starters[bpe->n_added_starters++] = b0;
        else if (b0 < 128u) bpe->n_added_starters = 5; }
    if (b0 < 128u) bpe->added_nibble_lut[b0 & 0x0Fu] |= (uint8_t)(1u << ((b0 >> 4) & 7u)); else bpe->has_non_ascii_added = 1;
    int32_t node = 0; for (uint32_t i = 0; i < len; i++) { uint8_t b = s[i]; uint16_t nxt = bpe->trie[node].child[b];
        if (nxt == 0u) { if (bpe->trie_count >= 65535) return -1; if (bpe->trie_count == bpe->trie_cap) {
                int32_t ncap = bpe->trie_cap * 2 > 65535 ? 65535 : bpe->trie_cap * 2;
                AddedTrieNode *nt = (AddedTrieNode *)realloc(bpe->trie, (size_t)ncap * sizeof(AddedTrieNode));
                if (!nt) return -1; memset(nt + bpe->trie_cap, 0, (size_t)(ncap - bpe->trie_cap) * sizeof(AddedTrieNode));
                bpe->trie = nt; bpe->trie_cap = ncap; }
            nxt = (uint16_t)bpe->trie_count++; bpe->trie[nxt].tok_id = -1; bpe->trie[node].child[b] = nxt; }
        node = (int32_t)nxt; } bpe->trie[node].tok_id = tok_id; return 0; }
HALO_INLINE int hex_val(uint8_t c) {
    return (c >= '0' && c <= '9') ? (c - '0') : ((c >= 'a' && c <= 'f') ? (c - 'a' + 10) : ((c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1));
}
int halo_parse_json_utf8_str(const uint8_t **pp, const uint8_t *end, uint8_t *dst, uint32_t dst_cap, uint32_t *out_len) {
    const uint8_t *p = *pp; while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    if (p >= end || *p++ != '"') return -1; uint32_t n = 0; while (p < end) { uint8_t c = *p++;
        if (c == '"') { *pp = p; *out_len = n; return 0; }
        if (c != '\\') { if (n >= dst_cap) return -1; dst[n++] = c; continue; } if (p >= end) return -1;
        uint8_t e = *p++, out_b = 0; if (e == '"' || e == '\\' || e == '/') out_b = e;
        else if (e == 'b') out_b = '\b'; else if (e == 'f') out_b = '\f';
        else if (e == 'n') out_b = '\n'; else if (e == 'r') out_b = '\r'; else if (e == 't') out_b = '\t'; else if (e == 'u') {
            if ((size_t)(end - p) < 4u) return -1;
            int h0 = hex_val(p[0]), h1 = hex_val(p[1]), h2 = hex_val(p[2]), h3 = hex_val(p[3]);
            if ((h0 | h1 | h2 | h3) < 0) return -1; uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3); p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu && (size_t)(end - p) >= 6u && p[0] == '\\' && p[1] == 'u') {
                int l0 = hex_val(p[2]), l1 = hex_val(p[3]), l2 = hex_val(p[4]), l3 = hex_val(p[5]);
                if ((l0 | l1 | l2 | l3) >= 0) { uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                    if (low >= 0xDC00u && low <= 0xDFFFu) { cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u)); p += 6; }
                } } if (cp < 0x80u) { if (n + 1u > dst_cap) return -1; dst[n++] = (uint8_t)cp; }
            else if (cp < 0x800u) { if (n + 2u > dst_cap) return -1; dst[n++] = (uint8_t)(0xC0u | (cp >> 6)); dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu)); }
            else if (cp < 0x10000u) { if (n + 3u > dst_cap) return -1; dst[n++] = (uint8_t)(0xE0u | (cp >> 12)); dst[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu)); }
            else { if (n + 4u > dst_cap) return -1; dst[n++] = (uint8_t)(0xF0u | (cp >> 18)); dst[n++] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)); dst[n++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)); dst[n++] = (uint8_t)(0x80u | (cp & 0x3Fu)); }
            continue; } else return -1; if (n >= dst_cap) return -1; dst[n++] = out_b; } return -1; }
int halo_bytelevel_utf8_to_raw(const TekkenBPE *bpe, const uint8_t *utf8, uint32_t ulen, uint8_t *raw, uint32_t *rlen) {
    uint32_t i = 0, out = 0; while (i < ulen) { uint8_t b = utf8[i]; uint32_t cp; if (b < 0x80u) { cp = b; i += 1u; }
        else if ((b & 0xE0u) == 0xC0u && i + 1u < ulen) { cp = (((uint32_t)(b & 0x1Fu)) << 6) | (uint32_t)(utf8[i + 1u] & 0x3Fu); i += 2u; }
        else return -1; if (cp >= 512u || bpe->cp_to_byte[cp] < 0) return -1; raw[out++] = (uint8_t)bpe->cp_to_byte[cp]; }
    *rlen = out; return 0; }
void halo_free_tekken_bpe(TekkenBPE *bpe) { if (!bpe) return;
    free(bpe->str_arena); free(bpe->vocab_ht); free(bpe->merge_ht); free(bpe->trie); free(bpe->is_special_id); free(bpe); }
TekkenBPE *halo_load_tekken_vocab_prefix(
    const uint8_t *map, size_t file_size, int ignore_merges, const uint8_t *added_blob, int32_t added_count, const uint8_t **out_merges_body
) { TekkenBPE *bpe = (TekkenBPE *)calloc(1, sizeof(TekkenBPE)); if (!bpe) return NULL; init_gpt2_byte_map(bpe->cp_to_byte);
    for (int i = 0; i < 256; i++) bpe->byte_id[i] = -1; bpe->ignore_merges = ignore_merges;
    int large_tok = (file_size > 24u * 1024u * 1024u); bpe->vocab_mask = large_tok ? ((1u << 19) - 1u) : ((1u << 18) - 1u);
    bpe->vocab_ht = (VocabSlot *)calloc(bpe->vocab_mask + 1u, sizeof(VocabSlot));
    bpe->merge_mask = large_tok ? ((1u << 20) - 1u) : ((1u << 19) - 1u);
    bpe->merge_ht = (MergeSlot *)calloc(bpe->merge_mask + 1u, sizeof(MergeSlot));
    bpe->arena_cap = 4u * 1024u * 1024u; bpe->str_arena = (uint8_t *)malloc(bpe->arena_cap);
    bpe->trie_cap = 8192; bpe->trie = (AddedTrieNode *)calloc((size_t)bpe->trie_cap, sizeof(AddedTrieNode));
    bpe->special_cap = 262144; bpe->is_special_id = (uint8_t *)calloc((size_t)bpe->special_cap, 1);
    if (!bpe->vocab_ht || !bpe->merge_ht || !bpe->str_arena || !bpe->trie || !bpe->is_special_id) { halo_free_tekken_bpe(bpe); return NULL; }
    bpe->trie[0].tok_id = -1; bpe->trie_count = 1; const uint8_t *ap = added_blob; int32_t max_id = -1;
    for (int32_t i = 0; i < added_count; i++) { int32_t tid = 0; uint32_t tlen = 0;
        memcpy(&tid, ap, 4); ap += 4; memcpy(&tlen, ap, 4); ap += 4; if (tid > max_id) max_id = tid;
        if (tid >= bpe->special_cap) { int32_t ncap = tid * 2 + 1024;
            uint8_t *ns = (uint8_t *)realloc(bpe->is_special_id, (size_t)ncap); if (!ns) { halo_free_tekken_bpe(bpe); return NULL; }
            memset(ns + bpe->special_cap, 0, (size_t)(ncap - bpe->special_cap));
            bpe->is_special_id = ns; bpe->special_cap = ncap; } if (tid >= 0) bpe->is_special_id[tid] = 1u;
        if (trie_insert(bpe, ap, tlen, tid) != 0) { halo_free_tekken_bpe(bpe); return NULL; } ap += tlen; }
    const uint8_t *end = map + file_size, *model_p = (const uint8_t *)memmem(map, file_size, "\"model\"", 7);
    const uint8_t *vocab_p = model_p ? (const uint8_t *)memmem(model_p, (size_t)(end - model_p), "\"vocab\"", 7) : NULL;
    if (!vocab_p) { halo_free_tekken_bpe(bpe); return NULL; } const uint8_t *p = vocab_p + 7; while (p < end && *p != '{') p++;
    if (p >= end) { halo_free_tekken_bpe(bpe); return NULL; } p++; uint8_t utf8_tmp[4096], raw_tmp[4096]; while (p < end) {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
        if (p < end && *p == '}') { p++; break; } uint32_t ulen = 0, rlen = 0;
        if (halo_parse_json_utf8_str(&p, end, utf8_tmp, sizeof(utf8_tmp), &ulen) != 0) { halo_free_tekken_bpe(bpe); return NULL; }
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ':')) p++;
        if (p >= end || *p < '0' || *p > '9') { halo_free_tekken_bpe(bpe); return NULL; } int32_t id = 0;
        while (p < end && *p >= '0' && *p <= '9') id = id * 10 + (*p++ - '0'); if (id > max_id) max_id = id;
        int is_spec = (id >= 0 && id < bpe->special_cap && bpe->is_special_id[id]);
        if (halo_bytelevel_utf8_to_raw(bpe, utf8_tmp, ulen, raw_tmp, &rlen) != 0) { if (is_spec) continue;
            halo_free_tekken_bpe(bpe); return NULL; }
        if (vocab_insert(bpe, raw_tmp, rlen, id, is_spec) != 0) { halo_free_tekken_bpe(bpe); return NULL; } }
    for (int b = 0; b < 256; b++) if (bpe->byte_id[b] < 0) { halo_free_tekken_bpe(bpe); return NULL; }
    bpe->vocab_size = max_id + 1; const uint8_t *merges_p = (const uint8_t *)memmem(p, (size_t)(end - p), "\"merges\"", 8);
    if (!merges_p) merges_p = (const uint8_t *)memmem(model_p, (size_t)(vocab_p - model_p), "\"merges\"", 8);
    if (!merges_p) { halo_free_tekken_bpe(bpe); return NULL; } const uint8_t *mp = merges_p + 8;
    while (mp < end && *mp != '[') mp++; if (mp >= end) { halo_free_tekken_bpe(bpe); return NULL; } *out_merges_body = mp + 1;
    return bpe; }
"""

_C_BPE_MERGES = r"""
#include "halo_native.h"
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef struct { uint64_t pair; uint32_t hash_idx; int32_t new_id; } ParsedMerge;
typedef struct { const TekkenBPE *bpe; const uint8_t *merges_body, *end; const uint32_t *offsets; uint32_t n_merges, next_chunk; int err_flag; ParsedMerge *out; } MergeParseJob;
HALO_INLINE int push_merge_off(uint32_t **offs, uint32_t *cap, uint32_t *cnt, uint32_t val) { if (*cnt == *cap) { *cap *= 2u;
        uint32_t *no = (uint32_t *)realloc(*offs, (size_t)(*cap) * sizeof(uint32_t)); if (!no) return -1; *offs = no; }
    (*offs)[(*cnt)++] = val; return 0; }
static int scan_merge_offsets(const uint8_t *body, const uint8_t *end, uint32_t **out_offs, uint32_t *out_count) {
    size_t len = (size_t)(end - body), pos = 0;
    uint32_t cap = 300000u, count = 0u, *offs = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t)); if (!offs) return -1;
    int in_str = 0, depth = 0, skip_first = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    const v32qi v_q = halo_splat32c('"'), v_bs = halo_splat32c('\\'), v_lb = halo_splat32c('['), v_rb = halo_splat32c(']');
    while (pos + 32u <= len) { v32qi v = *(const v32qi_u *)(body + pos);
        v32qi m12 = (v == v_q) | (v == v_bs) | (v == v_lb) | (v == v_rb);
        uint32_t m = (uint32_t)__builtin_ia32_pmovmskb256((v32qi)m12); if (skip_first) { m &= ~1u; skip_first = 0; }
        while (m) { uint32_t bit = (uint32_t)__builtin_ctz(m); m &= m - 1u; uint8_t c = body[pos + bit];
            if (in_str) { if (c == '\\') { if (bit < 31u) m &= ~(1u << (bit + 1u)); else skip_first = 1; } else if (c == '"') in_str = 0; }
            else if (c == '[') { if (depth == 0 && push_merge_off(&offs, &cap, &count, (uint32_t)(pos + bit)) != 0) { free(offs); return -1; } depth++; }
            else if (c == '"') { if (depth == 0 && push_merge_off(&offs, &cap, &count, (uint32_t)(pos + bit)) != 0) { free(offs); return -1; } in_str = 1; }
            else if (c == ']') { if (depth == 0) { *out_offs = offs; *out_count = count; return 0; } depth--; } } pos += 32u; }
#endif
    for (; pos < len; pos++) { if (skip_first) { skip_first = 0; continue; } uint8_t c = body[pos];
        if (in_str) { if (c == '\\') skip_first = 1; else if (c == '"') in_str = 0; }
        else if (c == '[') { if (depth == 0 && push_merge_off(&offs, &cap, &count, (uint32_t)pos) != 0) { free(offs); return -1; } depth++; }
        else if (c == '"') { if (depth == 0 && push_merge_off(&offs, &cap, &count, (uint32_t)pos) != 0) { free(offs); return -1; } in_str = 1; }
        else if (c == ']') { if (depth == 0) { *out_offs = offs; *out_count = count; return 0; } depth--; } }
    free(offs); return -1; }
static void *merge_parse_worker(void *arg) { MergeParseJob *job = (MergeParseJob *)arg; const TekkenBPE *bpe = job->bpe;
    uint8_t u_a[2048], u_b[2048], raw_a[2048], raw_b[2048], raw_ab[4096];
    while (!__atomic_load_n(&job->err_flag, __ATOMIC_RELAXED)) {
        uint32_t base = __atomic_fetch_add(&job->next_chunk, 2048u, __ATOMIC_RELAXED); if (base >= job->n_merges) break;
        uint32_t lim = base + 2048u > job->n_merges ? job->n_merges : base + 2048u; for (uint32_t r = base; r < lim; r++) {
            const uint8_t *p = job->merges_body + job->offsets[r]; uint32_t alen = 0, blen = 0; if (*p == '[') {
                p++; uint32_t ualen = 0, ublen = 0;
                if (halo_parse_json_utf8_str(&p, job->end, u_a, sizeof(u_a), &ualen) != 0) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
                while (p < job->end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
                if (halo_parse_json_utf8_str(&p, job->end, u_b, sizeof(u_b), &ublen) != 0 || halo_bytelevel_utf8_to_raw(bpe, u_a, ualen, raw_a, &alen) != 0 || halo_bytelevel_utf8_to_raw(bpe, u_b, ublen, raw_b, &blen) != 0) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
            } else { uint32_t ulen = 0, sp = UINT32_MAX;
                if (halo_parse_json_utf8_str(&p, job->end, u_a, sizeof(u_a), &ulen) != 0) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
                for (uint32_t k = 0; k < ulen; k++) if (u_a[k] == ' ') { sp = k; break; }
                if (sp == UINT32_MAX || halo_bytelevel_utf8_to_raw(bpe, u_a, sp, raw_a, &alen) != 0 || halo_bytelevel_utf8_to_raw(bpe, u_a + sp + 1u, ulen - sp - 1u, raw_b, &blen) != 0) { __atomic_store_n(&job->err_flag, 1, __ATOMIC_RELAXED); break; }
            } int32_t id_a = vocab_lookup(bpe, halo_hash_bytes(raw_a, alen), raw_a, alen);
            int32_t id_b = vocab_lookup(bpe, halo_hash_bytes(raw_b, blen), raw_b, blen);
            memcpy(raw_ab, raw_a, alen); memcpy(raw_ab + alen, raw_b, blen);
            int32_t id_ab = vocab_lookup(bpe, halo_hash_bytes(raw_ab, alen + blen), raw_ab, alen + blen);
            if (id_a < 0 || id_b < 0 || id_ab < 0) job->out[r].new_id = -1; else {
                uint64_t pair = (((uint64_t)(uint32_t)id_a) << 32) | (uint32_t)id_b;
                job->out[r].pair = pair; job->out[r].hash_idx = (uint32_t)hash_pair64(pair) & bpe->merge_mask; job->out[r].new_id = id_ab;
            } } } return NULL; }
HALO_EXPORT void *halo_load_tekken_bpe(const char *tokenizer_json_path, int ignore_merges, const uint8_t *added_blob, int32_t added_count, int num_threads) {
    if (!g_uflags_ready) return NULL; int fd = open(tokenizer_json_path, O_RDONLY); if (fd < 0) return NULL; struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    const uint8_t *map = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (map == MAP_FAILED) return NULL; const uint8_t *merges_body = NULL;
    TekkenBPE *bpe = halo_load_tekken_vocab_prefix(map, (size_t)st.st_size, ignore_merges, added_blob, added_count, &merges_body);
    if (!bpe) { munmap((void *)map, (size_t)st.st_size); return NULL; } uint32_t *offsets = NULL, n_merges = 0;
    if (scan_merge_offsets(merges_body, map + st.st_size, &offsets, &n_merges) != 0) {
        halo_free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; } if (n_merges > 0u) {
        ParsedMerge *parsed = (ParsedMerge *)malloc((size_t)n_merges * sizeof(ParsedMerge));
        if (!parsed) { free(offsets); halo_free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
        MergeParseJob job = { bpe, merges_body, map + st.st_size, offsets, n_merges, 0u, 0, parsed };
        int nt = (n_merges < 4096u || num_threads < 1) ? 1 : (num_threads > 16 ? 16 : num_threads); pthread_t tids[16];
        for (int t = 1; t < nt; t++) pthread_create(&tids[t], NULL, merge_parse_worker, &job); merge_parse_worker(&job);
        for (int t = 1; t < nt; t++) pthread_join(tids[t], NULL); free(offsets);
        if (job.err_flag) { free(parsed); halo_free_tekken_bpe(bpe); munmap((void *)map, (size_t)st.st_size); return NULL; }
        MergeSlot *mht = bpe->merge_ht; uint32_t mask = bpe->merge_mask; for (uint32_t r = 0; r < n_merges; r++) {
            if (parsed[r].new_id < 0) continue; uint64_t pair = parsed[r].pair; uint32_t idx = parsed[r].hash_idx;
            while (mht[idx].rank_plus1 != 0u) { if (mht[idx].pair == pair) goto next_m; idx = (idx + 1u) & mask; }
            mht[idx].pair = pair; mht[idx].rank_plus1 = r + 1u; mht[idx].new_id = parsed[r].new_id; next_m:; } free(parsed);
    } else free(offsets); munmap((void *)map, (size_t)st.st_size);
    for (uint32_t c0 = 0; c0 < 128u; c0++) for (uint32_t c1 = 0; c1 < 128u; c1++) {
        uint8_t pair[2] = { (uint8_t)c0, (uint8_t)c1 }; int32_t mid = -1;
        if (bpe->ignore_merges && bpe->max_vocab_len >= 2u) {
            int32_t wid = vocab_lookup(bpe, halo_hash_bytes(pair, 2u), pair, 2u);
            if (wid >= 0 && !(wid < bpe->special_cap && bpe->is_special_id[wid])) mid = wid; }
        if (mid < 0) { int32_t nid = -1; if (merge_lookup(bpe, bpe->byte_id[c0], bpe->byte_id[c1], &nid) != UINT32_MAX) mid = nid; }
        bpe->ascii_pair_id[(c0 << 7) | c1] = mid; }
    return bpe; }
"""

_C_BPE_MISS_UTF8 = r"""
#include "halo_native.h"
HALO_INLINE void heap_push(HeapNode *h, size_t *sz, HeapNode item) { size_t i = (*sz)++;
    for (; i > 0 && h[(i - 1) >> 1].key > item.key; i = (i - 1) >> 1) h[i] = h[(i - 1) >> 1]; h[i] = item; }
HALO_INLINE HeapNode heap_pop(HeapNode *h, size_t *sz) { HeapNode top = h[0], last = h[--(*sz)]; size_t n = *sz, i = 0;
    for (;;) { size_t l = (i << 1) + 1; if (l >= n) break; size_t c = (l + 1 < n && h[l + 1].key < h[l].key) ? (l + 1) : l;
        if (last.key <= h[c].key) break; h[i] = h[c]; i = c; } h[i] = last; return top; }
void halo_encode_bpe_miss(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *bytes, uint32_t len, uint32_t h32, WordCacheL1Slot *l1, WordCacheL2Slot *l2_set) {
    if (bpe->ignore_merges && len <= bpe->max_vocab_len) { int32_t wid = vocab_lookup(bpe, h32, bytes, len);
        if (wid >= 0 && !(wid < bpe->special_cap && bpe->is_special_id[wid])) {
            sc->ids[sc->used++] = wid; halo_store_wcache(l1, l2_set, h32, bytes, len, &wid, 1u); return; } }
    if (len > sc->sym_cap) { size_t ncap = (size_t)len * 2u + 256u; sc->syms = (BpeSym *)realloc(sc->syms, ncap * sizeof(BpeSym));
        sc->heap = (HeapNode *)realloc(sc->heap, ncap * 3u * sizeof(HeapNode)); sc->sym_cap = ncap; } BpeSym *syms = sc->syms;
    for (uint32_t i = 0; i < len; i++) { syms[i].id = bpe->byte_id[bytes[i]]; syms[i].prev = (int32_t)i - 1;
        syms[i].next = (i + 1u < len) ? (int32_t)(i + 1u) : -1; syms[i].ver = 1u; } if (len <= 64u) {
        for (uint32_t i = 0; i + 1u < len; i++) syms[i].rank = merge_lookup(bpe, syms[i].id, syms[i + 1u].id, &syms[i].new_id);
        syms[len - 1u].rank = UINT32_MAX; for (;;) { uint32_t best_rank = UINT32_MAX; int32_t best_pos = -1;
            for (int32_t p = 0; p != -1; p = syms[p].next) if (syms[p].rank < best_rank) { best_rank = syms[p].rank; best_pos = p; }
            if (best_pos < 0) break; int32_t nxt = syms[best_pos].next, nnxt = syms[nxt].next, prv = syms[best_pos].prev;
            syms[best_pos].id = syms[best_pos].new_id; syms[best_pos].next = nnxt;
            if (nnxt != -1) { syms[nnxt].prev = best_pos; syms[best_pos].rank = merge_lookup(bpe, syms[best_pos].id, syms[nnxt].id, &syms[best_pos].new_id); }
            else syms[best_pos].rank = UINT32_MAX;
            if (prv != -1) syms[prv].rank = merge_lookup(bpe, syms[prv].id, syms[best_pos].id, &syms[prv].new_id); } } else {
        HeapNode *heap = sc->heap; size_t hsz = 0; for (uint32_t i = 0; i + 1u < len; i++) {
            int32_t nid = -1; uint32_t r = merge_lookup(bpe, syms[i].id, syms[i + 1u].id, &nid);
            if (r != UINT32_MAX) heap_push(heap, &hsz, (HeapNode){ (((uint64_t)r) << 32) | i, (int32_t)(i + 1u), nid, 1u, 1u });
        } while (hsz > 0) { HeapNode top = heap_pop(heap, &hsz); int32_t l = (int32_t)(top.key & 0xFFFFFFFFull), r = top.right_pos;
            if (syms[l].ver != top.left_ver || syms[r].ver != top.right_ver || syms[l].next != r) continue;
            int32_t rr = syms[r].next, ll = syms[l].prev, nid = -1; uint32_t rk;
            syms[l].id = top.new_id; syms[l].ver++; syms[r].ver = 0; syms[l].next = rr; if (rr != -1) syms[rr].prev = l;
            if (ll != -1 && (rk = merge_lookup(bpe, syms[ll].id, syms[l].id, &nid)) != UINT32_MAX)
                heap_push(heap, &hsz, (HeapNode){ (((uint64_t)rk) << 32) | (uint32_t)ll, l, nid, syms[ll].ver, syms[l].ver });
            if (rr != -1 && (rk = merge_lookup(bpe, syms[l].id, syms[rr].id, &nid)) != UINT32_MAX)
                heap_push(heap, &hsz, (HeapNode){ (((uint64_t)rk) << 32) | (uint32_t)l, rr, nid, syms[l].ver, syms[rr].ver }); }
    } size_t start_used = sc->used;
    for (int32_t p = 0; p != -1; p = syms[p].next) sc->ids[sc->used++] = syms[p].id;
    halo_store_wcache(l1, l2_set, h32, bytes, len, sc->ids + start_used, (uint32_t)(sc->used - start_used)); }
HALO_INLINE int64_t match_ustar_wplus(const uint8_t *fl, int64_t n, int64_t q) { int64_t r = q, lw = -1;
    while (r < n && (fl[r] & F_U)) { if (fl[r] & F_W) lw = r; r++; }
    if (r < n && (fl[r] & F_W)) { r++; while (r < n && (fl[r] & F_W)) r++; return r; } return (lw >= q) ? (lw + 1) : -1; }
HALO_INLINE int64_t match_uplus_wstar(const uint8_t *fl, int64_t n, int64_t q) { if (q >= n || !(fl[q] & F_U)) return -1;
    int64_t r = q + 1; while (r < n && (fl[r] & F_U)) r++; while (r < n && (fl[r] & F_W)) r++; return r; }
static void pretokenize_utf8_segment(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t seg_len) {
    halo_ensure_ids(sc, (size_t)seg_len + 8u);
    if ((size_t)seg_len + 1u > sc->cp_cap) { size_t ncap = (size_t)seg_len * 2u + 4096u;
        sc->flags_buf = (uint8_t *)realloc(sc->flags_buf, ncap);
        sc->boff_buf = (uint32_t *)realloc(sc->boff_buf, ncap * sizeof(uint32_t)); sc->cp_cap = ncap; }
    uint8_t *fl = sc->flags_buf; uint32_t *boff = sc->boff_buf; int64_t ncp = 0; for (uint32_t i = 0; i < seg_len;) {
        boff[ncp] = i; uint8_t b = seg[i]; if (__builtin_expect(b < 0x80u, 1)) { fl[ncp++] = k_ascii_flags[b]; i += 1u; } else {
            uint32_t cp;
            if ((b & 0xE0u) == 0xC0u && i + 1u < seg_len) { cp = (((uint32_t)(b & 0x1Fu)) << 6) | (seg[i + 1u] & 0x3Fu); i += 2u; }
            else if ((b & 0xF0u) == 0xE0u && i + 2u < seg_len) { cp = (((uint32_t)(b & 0x0Fu)) << 12) | (((uint32_t)(seg[i + 1u] & 0x3Fu)) << 6) | (seg[i + 2u] & 0x3Fu); i += 3u; }
            else if ((b & 0xF8u) == 0xF0u && i + 3u < seg_len) { cp = (((uint32_t)(b & 0x07u)) << 18) | (((uint32_t)(seg[i + 1u] & 0x3Fu)) << 12) | (((uint32_t)(seg[i + 2u] & 0x3Fu)) << 6) | (seg[i + 3u] & 0x3Fu); i += 4u; }
            else { cp = 0xFFFDu; i += 1u; } fl[ncp++] = (cp < 0x110000u) ? g_uflags[cp] : 0u; } } boff[ncp] = seg_len;
    for (int64_t pos = 0; pos < ncp;) { uint8_t f0 = fl[pos]; int64_t end = -1;
        if ((f0 & F_P) && pos + 1 < ncp && (fl[pos + 1] & (F_U | F_W)) == F_W) { end = pos + 2; while (end < ncp && (fl[end] & F_W)) end++; }
        else if ((f0 & (F_U | F_W)) == F_W) { end = pos + 1; while (end < ncp && (fl[end] & F_W)) end++; } else {
            int p1 = (f0 & F_P) && (pos + 1 < ncp) && (fl[pos + 1] & (F_U | F_W)), p0 = (f0 & (F_U | F_W)) != 0;
            if (p1) end = match_ustar_wplus(fl, ncp, pos + 1); if (end < 0 && p0) end = match_ustar_wplus(fl, ncp, pos);
            if (end < 0 && p1) end = match_uplus_wstar(fl, ncp, pos + 1);
            if (end < 0 && p0) end = match_uplus_wstar(fl, ncp, pos); if (end < 0 && (f0 & F_N)) end = pos + 1; if (end < 0) {
                int64_t q = (seg[boff[pos]] == ' ') ? (pos + 1) : pos; if (q < ncp && (fl[q] & F_Q)) { end = q + 1;
                    while (end < ncp && (fl[end] & F_Q)) end++; while (end < ncp && (fl[end] & F_CRLF_SLASH)) end++;
                } else if (f0 & F_WS) { int64_t r = pos, lc = -1;
                    while (r < ncp && (fl[r] & F_WS)) { if (fl[r] & F_CRLF) lc = r; r++; }
                    end = (lc >= pos) ? (lc + 1) : ((r < ncp && r - pos >= 2) ? (r - 1) : r); } else end = pos + 1; } }
        encode_piece_fast(bpe, sc, seg + boff[pos], boff[end] - boff[pos]); pos = end; } }
HALO_INLINE int is_ascii_alnum(uint8_t c) { return (k_ascii_flags[c & 0x7Fu] & (F_U | F_W | F_N)) != 0u; }
void halo_dispatch_mixed_segment(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t len) {
    uint32_t ascii_pos = 0u, p = 0u; while (p < len) {
#if defined(__x86_64__) && defined(__AVX2__)
        while (p + 32u <= len && __builtin_ia32_pmovmskb256(*(const v32qi_u *)(seg + p)) == 0) p += 32u;
#endif
        while (p < len && seg[p] < 0x80u) p++;
        if (p >= len) break;
        uint32_t back_lim = (p > ascii_pos + 128u) ? (p - 128u) : ascii_pos, cut = p;
        while (cut > back_lim && !(seg[cut] == ' ' && is_ascii_alnum(seg[cut - 1u]))) cut--;
        if (cut > ascii_pos && seg[cut] == ' ' && is_ascii_alnum(seg[cut - 1u])) {
            halo_pretokenize_ascii_segment(bpe, sc, seg + ascii_pos, cut - ascii_pos); ascii_pos = cut; }
        p++; for (;;) { while (p < len && seg[p] >= 0x80u) p++;
            uint32_t slim = (p + 96u < len) ? (p + 96u) : len, q = p, found = 0u;
            while (q < slim && seg[q] < 0x80u) {
                if (q > ascii_pos && seg[q] == ' ' && is_ascii_alnum(seg[q - 1u])) { found = q; break; } q++; }
            if (found > 0u) { pretokenize_utf8_segment(bpe, sc, seg + ascii_pos, found - ascii_pos); ascii_pos = p = found; break; }
            if (q >= len) { pretokenize_utf8_segment(bpe, sc, seg + ascii_pos, len - ascii_pos); return; }
            p = (seg[q] >= 0x80u) ? (q + 1u) : q; } }
    if (ascii_pos < len) halo_pretokenize_ascii_segment(bpe, sc, seg + ascii_pos, len - ascii_pos); }
"""

_C_BPE_HOT = r"""
#include "halo_native.h"
HALO_INLINE int64_t scan_ascii_lower(const uint8_t *seg, int64_t ncp, int64_t r) {
#if defined(__x86_64__) && defined(__SSE2__)
    const v16i8 v31 = halo_splat16i(31), vm103 = halo_splat16i(-103); while (r + 16 <= ncp) {
        int bad = __builtin_ia32_pmovmskb128((v16qi)((*(const v16i8_u *)(seg + r) + v31) > vm103));
        if (__builtin_expect(bad != 0, 1)) return r + __builtin_ctz((uint32_t)bad); r += 16; }
#endif
    while (r < ncp && (uint8_t)(seg[r] - 'a') < 26u) r++; return r; }
void halo_pretokenize_ascii_segment(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t seg_len) {
    halo_ensure_ids(sc, (size_t)seg_len + 8u);
    for (int64_t ncp = (int64_t)seg_len, pos = 0; pos < ncp;) { uint8_t c0 = seg[pos];
        if (__builtin_expect(c0 == ' ' && pos + 1 < ncp && (uint8_t)(seg[pos + 1] - 'a') < 26u, 1)) {
            int64_t end = scan_ascii_lower(seg, ncp, pos + 2); encode_piece_fast(bpe, sc, seg + pos, (uint32_t)(end - pos)); pos = end; continue; }
        if ((uint8_t)(c0 - 'a') < 26u) {
            int64_t end = scan_ascii_lower(seg, ncp, pos + 1); encode_piece_fast(bpe, sc, seg + pos, (uint32_t)(end - pos)); pos = end; continue; }
        uint8_t f0 = k_ascii_flags[c0]; int64_t end;
        if ((f0 & F_P) && pos + 1 < ncp && (k_ascii_flags[seg[pos + 1]] & (F_U | F_W))) { int64_t r = pos + 1;
            if (k_ascii_flags[seg[r]] & F_W) end = scan_ascii_lower(seg, ncp, r + 1);
            else { r++; while (r < ncp && (k_ascii_flags[seg[r]] & F_U)) r++; end = scan_ascii_lower(seg, ncp, r); }
        } else if (f0 & (F_U | F_W)) { int64_t r = pos + 1; while (r < ncp && (k_ascii_flags[seg[r]] & F_U)) r++; end = scan_ascii_lower(seg, ncp, r);
        } else if (f0 & F_N) end = pos + 1; else { int64_t q = (c0 == ' ') ? (pos + 1) : pos;
            if (q < ncp && (k_ascii_flags[seg[q]] & F_Q)) { int64_t r = q + 1; while (r < ncp && (k_ascii_flags[seg[r]] & F_Q)) r++;
                while (r < ncp && (k_ascii_flags[seg[r]] & F_CRLF_SLASH)) r++; end = r; } else if (f0 & F_WS) { int64_t r = pos, lc = -1;
                while (r < ncp && (k_ascii_flags[seg[r]] & F_WS)) { if (k_ascii_flags[seg[r]] & F_CRLF) lc = r; r++; }
                end = (lc >= pos) ? (lc + 1) : ((r < ncp && r - pos >= 2) ? (r - 1) : r); } else end = pos + 1; }
        encode_piece_fast(bpe, sc, seg + pos, (uint32_t)(end - pos)); pos = end; } }
HALO_INLINE void dispatch_seg(const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *seg, uint32_t len, uint32_t non_ascii) {
    if (len == 0u) return;
    if (non_ascii == 0u) halo_pretokenize_ascii_segment(bpe, sc, seg, len); else halo_dispatch_mixed_segment(bpe, sc, seg, len); }
HALO_INLINE void emit_one(ThreadScratch *sc, int32_t id) { halo_ensure_ids(sc, 1u); sc->ids[sc->used++] = id; }
HALO_INLINE int32_t match_added_trie(const TekkenBPE *bpe, const uint8_t *txt, uint32_t len, uint32_t i, uint32_t *best_end) {
    int32_t node = 0, best_id = -1; for (uint32_t j = i; j < len; j++) { uint16_t nxt = bpe->trie[node].child[txt[j]];
        if (nxt == 0u) break; node = (int32_t)nxt;
        if (bpe->trie[node].tok_id >= 0) { best_id = bpe->trie[node].tok_id; *best_end = j + 1u; } } return best_id; }
void halo_encode_full_document(
    const TekkenBPE *bpe, ThreadScratch *sc, const uint8_t *txt, uint32_t len, int append_eos, int32_t eos_id, int truncate_len
) { if (len == 0u) return; size_t doc_start = sc->used; uint32_t seg_start = 0u, i = 0u, seg_non_ascii = 0u;
#if defined(__x86_64__) && defined(__AVX2__)
    const int fast2 = (!bpe->has_non_ascii_added && bpe->n_added_starters <= 2);
    const v32qi v_s0 = halo_splat32c((char)(bpe->n_added_starters >= 1 ? bpe->added_starters[0] : 0));
    const v32qi v_s1 = halo_splat32c((char)(bpe->n_added_starters >= 2 ? bpe->added_starters[1] : bpe->added_starters[0]));
    v32qi v_added; memcpy(&v_added, bpe->added_nibble_lut, 16); memcpy((char *)&v_added + 16, bpe->added_nibble_lut, 16);
    static const v32qi v_bits = {1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128,1,2,4,8,16,32,64,-128};
    const v32qi v_0f = halo_splat32c(0x0F), v_07 = halo_splat32c(0x07); while (i + 32u <= len) {
        v32qi v = *(const v32qi_u *)(txt + i); uint32_t hi_mask = (uint32_t)__builtin_ia32_pmovmskb256(v), hit;
        if (__builtin_expect(fast2, 1)) hit = bpe->n_added_starters ? (uint32_t)__builtin_ia32_pmovmskb256((v == v_s0) | (v == v_s1)) : 0u;
        else { v32qi bit = __builtin_ia32_pshufb256(v_bits, ((v32qi)((v16u16)v >> 4)) & v_07);
            v32qi m = __builtin_ia32_pshufb256(v_added, v & v_0f) & bit;
            hit = (uint32_t)__builtin_ia32_pmovmskb256((v32qi)(m == bit));
            hit = bpe->has_non_ascii_added ? (hit | hi_mask) : (hit & ~hi_mask); }
        while (__builtin_expect(hit != 0u, 0)) {
            uint32_t bit = (uint32_t)__builtin_ctz(hit); hit &= hit - 1u; uint32_t pos = i + bit, best_end = pos;
            int32_t best_id = bpe->added_first[txt[pos]] ? match_added_trie(bpe, txt, len, pos, &best_end) : -1;
            if (best_id >= 0) { seg_non_ascii |= hi_mask & (bit ? ((1u << bit) - 1u) : 0u);
                dispatch_seg(bpe, sc, txt + seg_start, pos - seg_start, seg_non_ascii); emit_one(sc, best_id);
                i = seg_start = best_end; seg_non_ascii = 0u; goto next_vec; } }
        seg_non_ascii |= hi_mask; i += 32u; next_vec:; }
#endif
    while (i < len) { if (__builtin_expect(bpe->added_first[txt[i]], 0)) { uint32_t best_end = i;
            int32_t best_id = match_added_trie(bpe, txt, len, i, &best_end); if (best_id >= 0) {
                dispatch_seg(bpe, sc, txt + seg_start, i - seg_start, seg_non_ascii); emit_one(sc, best_id);
                i = seg_start = best_end; seg_non_ascii = 0u; continue; } } seg_non_ascii |= (uint32_t)(txt[i] & 0x80u); i++; }
    dispatch_seg(bpe, sc, txt + seg_start, len - seg_start, seg_non_ascii); if (truncate_len > 0) {
        size_t cap = (append_eos && eos_id >= 0) ? (size_t)(truncate_len - 1) : (size_t)truncate_len;
        if (sc->used - doc_start > cap) sc->used = doc_start + cap; } if (append_eos && eos_id >= 0) emit_one(sc, eos_id); }
"""

_C_BPE_API = r"""
#include "halo_native.h"
#include <pthread.h>
typedef struct { void *offs; int32_t *vals; int32_t kept; int64_t toks; int is_large; } ArrowSlice;
typedef struct { const TekkenBPE *bpe; const int32_t *in_offs32; const int64_t *in_offs64;
    int in_is_large, append_eos, truncate_len; int32_t eos_id, num_docs, n_slices, next_idx;
    const uint8_t *in_data, *null_bitmap; int64_t bit_offset; ArrowSlice *slices; } EncodeJob;
static void *encode_slices_worker(void *varg) {
    EncodeJob *job = (EncodeJob *)varg; ThreadScratch sc; memset(&sc, 0, sizeof(sc));
    sc.cp_cap = 8192; sc.flags_buf = (uint8_t *)malloc(sc.cp_cap); sc.boff_buf = (uint32_t *)malloc(sc.cp_cap * 4u);
    sc.sym_cap = 256; sc.syms = (BpeSym *)malloc(sc.sym_cap * sizeof(BpeSym)); sc.heap = (HeapNode *)malloc(sc.sym_cap * 3u * sizeof(HeapNode));
    sc.wcache_l1 = (WordCacheL1Slot *)calloc(L1_WCACHE_SLOTS, sizeof(WordCacheL1Slot));
    sc.wcache_l2 = (WordCacheL2Slot *)calloc(L2_WCACHE_SETS * 2u, sizeof(WordCacheL2Slot));
    for (;;) { int32_t s = __atomic_fetch_add(&job->next_idx, 1, __ATOMIC_RELAXED); if (s >= job->n_slices) break;
        int32_t d0 = (int32_t)(((int64_t)s * job->num_docs) / job->n_slices), d1 = (int32_t)(((int64_t)(s + 1) * job->num_docs) / job->n_slices);
        if (d1 <= d0) continue;
        size_t b0 = job->in_is_large ? (size_t)job->in_offs64[d0] : (size_t)job->in_offs32[d0];
        size_t b1 = job->in_is_large ? (size_t)job->in_offs64[d1] : (size_t)job->in_offs32[d1], sb = (b1 > b0) ? (b1 - b0) : 0u;
        sc.used = 0u; sc.cap = sb / 3u + (size_t)(d1 - d0) + 4096u; sc.ids = (int32_t *)halo_aligned_alloc64(sc.cap * 4u);
        int64_t *tmp_o = (int64_t *)malloc((size_t)(d1 - d0 + 1) * 8u); int32_t kept = 0;
        for (int32_t d = d0; d < d1; d++) {
            if (job->null_bitmap && !((job->null_bitmap[(job->bit_offset + d) >> 3] >> ((job->bit_offset + d) & 7)) & 1u)) continue;
            size_t s0 = job->in_is_large ? (size_t)job->in_offs64[d] : (size_t)job->in_offs32[d];
            size_t s1 = job->in_is_large ? (size_t)job->in_offs64[d + 1] : (size_t)job->in_offs32[d + 1], before = sc.used;
            if (s1 > s0) halo_encode_full_document(job->bpe, &sc, job->in_data + s0, (uint32_t)(s1 - s0), job->append_eos, job->eos_id, job->truncate_len);
            if (sc.used > before) tmp_o[kept++] = (int64_t)before; }
        tmp_o[kept] = (int64_t)sc.used;
        if (kept == 0) { free(sc.ids); sc.ids = NULL; } else {
            int lg = (sc.used > 0x7FFFFFFFull) ? 1 : 0; void *ob = halo_aligned_alloc64((size_t)(kept + 1) * (lg ? 8u : 4u));
            if (lg) memcpy(ob, tmp_o, (size_t)(kept + 1) * 8u); else for (int32_t k = 0; k <= kept; k++) ((int32_t *)ob)[k] = (int32_t)tmp_o[k];
            job->slices[s] = (ArrowSlice){ ob, sc.ids, kept, (int64_t)sc.used, lg }; sc.ids = NULL; }
        free(tmp_o); }
    free(sc.flags_buf); free(sc.boff_buf); free(sc.syms); free(sc.heap); free(sc.wcache_l1); free(sc.wcache_l2); return NULL; }
HALO_EXPORT int halo_encode_tekken( void *bpe_handle, const void *in_offsets, const uint8_t *in_data, const uint8_t *null_bitmap,
    const int64_t *params, void **out_ptrs, int64_t *out_meta ) {
    int in_is_large = (int)params[0], append_eos = (int)params[3], truncate_len = (int)params[5];
    int build_mask = (int)params[6], num_threads = (int)params[7], mode_slabs = (int)params[8];
    int64_t bit_offset = params[1]; int32_t num_docs = (int32_t)params[2], eos_id = (int32_t)params[4];
    if (!bpe_handle || num_docs < 0) return -1; int nt = num_threads < 1 ? 1 : (num_threads > 64 ? 64 : num_threads);
    if (num_docs > 0 && nt > num_docs) nt = num_docs; EncodeJob job; memset(&job, 0, sizeof(job));
    job.bpe = (const TekkenBPE *)bpe_handle; job.in_is_large = in_is_large; job.in_data = in_data;
    if (in_is_large) job.in_offs64 = (const int64_t *)in_offsets; else job.in_offs32 = (const int32_t *)in_offsets;
    job.null_bitmap = null_bitmap; job.bit_offset = bit_offset; job.num_docs = num_docs;
    job.append_eos = append_eos; job.eos_id = eos_id; job.truncate_len = truncate_len;
    job.n_slices = (num_docs < 2048 || nt <= 1) ? 1 : (nt * 4);
    job.slices = (ArrowSlice *)calloc((size_t)job.n_slices, sizeof(ArrowSlice)); pthread_t tids[64];
    for (int t = 1; t < nt; t++) pthread_create(&tids[t], NULL, encode_slices_worker, &job);
    if (num_docs > 0) encode_slices_worker(&job); for (int t = 1; t < nt; t++) pthread_join(tids[t], NULL);
    int32_t kept = 0, n_out = 0, any_lg = 0; int64_t total_toks = 0, max_stoks = 0;
    for (int32_t s = 0; s < job.n_slices; s++) if (job.slices[s].kept > 0) {
        kept += job.slices[s].kept; total_toks += job.slices[s].toks; n_out++; any_lg |= job.slices[s].is_large;
        if (job.slices[s].toks > max_stoks) max_stoks = job.slices[s].toks; }
    if (mode_slabs) { TokenSlabs *ts = (TokenSlabs *)calloc(1, sizeof(TokenSlabs)); int32_t k = 0, sv = 0;
        ts->kept_rows = kept; ts->total_tokens = total_toks; ts->n_slices = n_out;
        ts->slice_vals = (int32_t **)malloc(((size_t)n_out + 1u) * sizeof(int32_t *));
        ts->doc_ptrs = (const int32_t **)malloc(((size_t)kept + 1u) * sizeof(int32_t *));
        ts->doc_lens = (uint32_t *)malloc(((size_t)kept + 1u) * 4u);
        for (int32_t s = 0; s < job.n_slices; s++) if (job.slices[s].kept > 0) { ArrowSlice *sl = &job.slices[s];
            ts->slice_vals[sv++] = sl->vals;
            for (int32_t j = 0; j < sl->kept; j++) {
                int64_t o0 = sl->is_large ? ((int64_t *)sl->offs)[j] : ((int32_t *)sl->offs)[j];
                int64_t o1 = sl->is_large ? ((int64_t *)sl->offs)[j + 1] : ((int32_t *)sl->offs)[j + 1];
                ts->doc_ptrs[k] = sl->vals + o0; ts->doc_lens[k++] = (uint32_t)(o1 - o0); }
            free(sl->offs); }
        free(job.slices); out_ptrs[0] = ts; out_meta[0] = kept; out_meta[1] = total_toks; return 0; }
    uint64_t *desc = (uint64_t *)halo_aligned_alloc64(((size_t)n_out * 4u + 1u) * 8u); int32_t m = 0;
    for (int32_t s = 0; s < job.n_slices; s++) if (job.slices[s].kept > 0) { ArrowSlice *sl = &job.slices[s];
        if (any_lg && !sl->is_large) { int64_t *w = (int64_t *)halo_aligned_alloc64((size_t)(sl->kept + 1) * 8u);
            for (int32_t k = 0; k <= sl->kept; k++) w[k] = ((int32_t *)sl->offs)[k]; free(sl->offs); sl->offs = w; }
        desc[m * 4] = (uint64_t)(uintptr_t)sl->offs; desc[m * 4 + 1] = (uint64_t)(uintptr_t)sl->vals;
        desc[m * 4 + 2] = (uint64_t)sl->kept; desc[m * 4 + 3] = (uint64_t)sl->toks; m++; }
    int32_t *ones = (build_mask && max_stoks > 0) ? (int32_t *)halo_aligned_alloc64((size_t)max_stoks * 4u) : NULL;
    if (ones) for (int64_t i = 0; i < max_stoks; i++) ones[i] = 1;
    free(job.slices); out_ptrs[0] = desc; out_ptrs[1] = ones; out_ptrs[2] = (void *)(uintptr_t)max_stoks;
    out_meta[0] = kept; out_meta[1] = n_out; out_meta[2] = any_lg; return 0; }
"""

TEKKEN_C_UNITS: tuple[tuple[str, str, str], ...] = (
    ("bpe_vocab", _C_BPE_VOCAB, "-O1"),
    ("bpe_merges", _C_BPE_MERGES, "-O1"),
    ("bpe_miss_utf8", _C_BPE_MISS_UTF8, "-O1"),
    ("bpe_hot", _C_BPE_HOT, "-O1"),
    ("bpe_api", _C_BPE_API, "-O1"),
)


class NativeTokenSlabs:
    """RAII holder for per-thread C99 token slabs consumed directly by fused BFD packing."""

    __slots__ = ("_lib", "_ptr", "kept_rows", "total_tokens")

    def __init__(self, ptr: int, kept_rows: int, total_tokens: int, lib: ctypes.CDLL) -> None:
        self._ptr, self._lib, self.kept_rows, self.total_tokens = ptr, lib, kept_rows, total_tokens

    def take_ptr(self) -> int:
        ptr, self._ptr = self._ptr, 0
        return ptr

    def __del__(self) -> None:
        if self._ptr:
            self._lib.halo_free_token_slabs(ctypes.c_void_p(self._ptr))
            self._ptr = 0


def parse_tokenizer_json_header(tokenizer_json_path: str) -> dict[str, Any] | None:
    """Parse the non-vocab header of a HuggingFace tokenizer.json file in <1 ms."""
    try:
        with open(tokenizer_json_path, "rb") as fh:
            raw = fh.read(1_048_576)
        for buf in (raw, None):
            data = buf if buf is not None else Path(tokenizer_json_path).read_bytes()
            if (v_idx := data.find(b'"vocab"', max(0, data.find(b'"model"')))) > 0:
                for suffix in (b'"vocab":{}}}', b'"vocab":{}}'):
                    try:
                        return json.loads(data[:v_idx] + suffix)
                    except ValueError:
                        continue
            if buf is None:
                return json.loads(data)
    except Exception:
        return None
    return None


def _read_trailing_ints(buf: bytes, count: int) -> list[int]:
    vals, p = [], len(buf) - 1
    for _ in range(count):
        while p > 0 and buf[p] in b" \t\r\n,":
            p -= 1
        end_d = p + 1
        while p > 0 and 48 <= buf[p] <= 57:
            p -= 1
        if p + 1 >= end_d:
            break
        vals.append(int(buf[p + 1 : end_d]))
        if (q := buf.rfind(b",", 0, p + 1)) < 0:
            break
        p = q - 1
    return vals


def fast_tokenizer_vocab_len(tokenizer_json_path: str, added_tokens: list[dict[str, Any]]) -> int | None:
    """Resolve exact len(tokenizer) via zero-copy mmap scan without allocating multi-MB Python buffers."""
    try:
        max_added = max((int(t["id"]) for t in added_tokens if "id" in t), default=-1)
        if os.path.getsize(tokenizer_json_path) <= 1_048_576:
            vocab = json.loads(Path(tokenizer_json_path).read_bytes()).get("model", {}).get("vocab", {})
            return max(len(vocab), max((int(v) for v in vocab.values()), default=-1) + 1, max_added + 1)
        with open(tokenizer_json_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            m_idx = mm.find(b'"model"')
            v_idx = mm.find(b'"vocab"', max(0, m_idx)) if m_idx >= 0 else -1
            m_off = mm.find(b'"merges"', max(0, v_idx)) if v_idx > 0 else -1
            brace = mm.rfind(b"}", v_idx, m_off) if (v_idx > 0 and m_off > v_idx) else -1
            if brace > 0 and not mm[brace + 1 : m_off].strip(b" \t\r\n,"):
                t = _read_trailing_ints(mm[max(v_idx, brace - 256) : brace], 3)
                if len(t) == 3 and t[0] == t[1] + 1 == t[2] + 2:
                    return max(t[0] + 1, max_added + 1)
                vocab = json.loads(b"{" + mm[v_idx : brace + 1] + b"}")["vocab"]
                return max(len(vocab), max((int(v) for v in vocab.values()), default=-1) + 1, max_added + 1)
    except Exception:
        return None
    return None


def is_supported_tekken_header(header: dict[str, Any]) -> bool:
    pre, model = header.get("pre_tokenizer"), header.get("model")
    steps = pre.get("pretokenizers") if isinstance(pre, dict) and pre.get("type") == "Sequence" else None
    if (
        header.get("normalizer") is not None
        or not isinstance(steps, list)
        or len(steps) != 2
        or not isinstance(model, dict)
    ):
        return False
    sp, bl = steps[0], steps[1]
    if not (isinstance(sp, dict) and isinstance(bl, dict)):
        return False
    pat = (sp.get("pattern") or {}).get("Regex")
    sp_ok = (sp.get("type"), sp.get("behavior"), sp.get("invert"), pat) == ("Split", "Isolated", False, TEKKEN_REGEX)
    bl_ok = (bl.get("type"), bl.get("add_prefix_space"), bl.get("use_regex"), model.get("type")) == (
        "ByteLevel",
        False,
        False,
        "BPE",
    )
    m_ok = (
        model.get("byte_fallback") is not True
        and not model.get("continuing_subword_prefix")
        and not model.get("end_of_word_suffix")
    )
    bad_tok = any(
        t.get("lstrip") or t.get("rstrip") or t.get("single_word") for t in (header.get("added_tokens") or [])
    )
    return sp_ok and bl_ok and m_ok and not bad_tok


def resolve_tekken_bpe_handle(tokenizer_json_path: str, num_threads: int | None = None) -> ctypes.c_void_p | None:
    """Return a cached C99 TekkenBPE handle when ``tokenizer_json_path`` uses the exact Tekken BPE layout."""
    if not os.path.isfile(tokenizer_json_path):
        return None
    st = os.stat(tokenizer_json_path)
    if (key := (os.path.abspath(tokenizer_json_path), st.st_size, st.st_mtime_ns)) in _bpe_handles:
        return _bpe_handles[key]
    hdr = parse_tokenizer_json_header(tokenizer_json_path)
    ok = bool(hdr and is_supported_tekken_header(hdr))
    lib = load_compiled_c_lib(TEKKEN_C_UNITS, "halo_load_tekken_bpe", key="bpe") if ok else None
    if lib is None or hdr is None:
        return None
    added = hdr.get("added_tokens") or []
    parts = [
        int(t["id"]).to_bytes(4, "little", signed=True)
        + len(c := str(t["content"]).encode()).to_bytes(4, "little")
        + c
        for t in added
    ]
    ign = int(bool((hdr.get("model") or {}).get("ignore_merges")))
    nt = max(1, min(num_threads or available_cpu_count(), available_cpu_count()))
    if not (
        handle := lib.halo_load_tekken_bpe(os.fsencode(tokenizer_json_path), ign, b"".join(parts), len(added), nt)
    ):
        return None
    _bpe_handles[key] = ctypes.c_void_p(handle)
    return _bpe_handles[key]


def _run_tekken_encode(
    col: pa.ChunkedArray, tok_json: str, mask: bool, slabs: bool, **kw: Any
) -> tuple[ctypes.CDLL, Any, Any] | None:
    nt, eos_id = kw["num_threads"], kw["eos_id"]
    handle = resolve_tekken_bpe_handle(tok_json, nt)
    lib = load_compiled_c_lib(TEKKEN_C_UNITS, "halo_encode_tekken", key="bpe") if handle is not None else None
    arr = (col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()) if lib is not None else None
    is_str = arr is not None and (pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type))
    if lib is None or handle is None or arr is None or not is_str:
        return None
    large, (v_buf, o_buf, d_buf) = int(pa.types.is_large_string(arr.type)), arr.buffers()
    o_ptr = ctypes.c_void_p(int(o_buf.address) + arr.offset * (8 if large else 4) if o_buf is not None else 0)
    d_ptr = ctypes.c_void_p(int(d_buf.address) if d_buf is not None else 0)
    v_ptr = ctypes.c_void_p(int(v_buf.address)) if (v_buf is not None and arr.null_count > 0) else None
    ae, eid, tr = (
        int(kw["append_eos"] and eos_id is not None),
        (int(eos_id) if eos_id is not None else -1),
        int(kw["truncate_max_length"] or 0),
    )
    p = (ctypes.c_int64 * 9)(large, int(arr.offset), len(arr), ae, eid, tr, int(mask), max(1, nt), int(slabs))
    ptrs, meta = (ctypes.c_void_p * 3)(), (ctypes.c_int64 * 3)()
    return (lib, ptrs, meta) if lib.halo_encode_tekken(handle, o_ptr, d_ptr, v_ptr, p, ptrs, meta) == 0 else None


def encode_tekken_column_to_arrow(
    column: pa.ChunkedArray, tokenizer_json_path: str, *, include_attention_mask: bool, **kw: Any
) -> tuple[pa.Table, int] | None:
    """Tokenize an Arrow string column into a zero-copy sliced ListArray Table without flat-buffer gather."""
    if (res := _run_tekken_encode(column, tokenizer_json_path, include_attention_mask, False, **kw)) is None:
        return None
    lib, ptrs, meta = res
    kept, n_out, large = int(meta[0]), int(meta[1]), bool(meta[2])
    raw = list((ctypes.c_uint64 * (4 * n_out)).from_address(int(ptrs[0]))) if n_out > 0 else []
    lib.halo_free(ctypes.c_void_p(int(ptrs[0] or 0)))
    names = ["input_ids", *(("attention_mask",) if include_attention_mask else ())]
    if n_out == 0:
        empty = pa.array([], type=pa.list_(pa.int32()))
        return pa.Table.from_arrays([empty, empty] if include_attention_mask else [empty], names=names), 0
    lcls, otype, ow = (pa.LargeListArray, pa.int64(), 8) if large else (pa.ListArray, pa.int32(), 4)
    ones_pa = foreign_pa_buffer(ptrs[1], int(ptrs[2] or 0) * 4, lib) if (include_attention_mask and ptrs[1]) else None
    id_chunks, mask_chunks = [], []
    for m in range(n_out):
        oa, va, ks, ts = raw[4 * m], raw[4 * m + 1], raw[4 * m + 2], raw[4 * m + 3]
        o_arr = pa.Array.from_buffers(otype, ks + 1, [None, foreign_pa_buffer(oa, (ks + 1) * ow, lib)])
        id_chunks.append(
            lcls.from_arrays(o_arr, pa.Array.from_buffers(pa.int32(), ts, [None, foreign_pa_buffer(va, ts * 4, lib)]))
        )
        if ones_pa is not None:
            mask_chunks.append(
                lcls.from_arrays(o_arr, pa.Array.from_buffers(pa.int32(), ts, [None, ones_pa.slice(0, ts * 4)]))
            )
    cols: list[Any] = [id_chunks[0] if n_out == 1 else pa.chunked_array(id_chunks)]
    if ones_pa is not None:
        cols.append(mask_chunks[0] if n_out == 1 else pa.chunked_array(mask_chunks))
    return pa.Table.from_arrays(cols, names=names), kept


def encode_tekken_column_to_slabs(
    column: pa.ChunkedArray, tokenizer_json_path: str, **kw: Any
) -> tuple[NativeTokenSlabs, int] | None:
    """Tokenize an Arrow string column into per-thread C99 slabs without intermediate flat values gather."""
    if (res := _run_tekken_encode(column, tokenizer_json_path, False, True, **kw)) is None or not res[1][0]:
        return None
    lib, ptrs, meta = res
    return NativeTokenSlabs(int(ptrs[0]), int(meta[0]), int(meta[1]), lib), int(meta[0])


def encode_fast_backend_column_to_arrow(
    col: pa.ChunkedArray, backend: Any, *, include_attention_mask: bool, **kw: Any
) -> tuple[pa.Table, int]:
    """Bounded-thread in-process Rust encoder fallback for non-Tekken fast tokenizers."""
    texts = [t for t in col.to_pylist() if isinstance(t, str) and t]
    eos_id, trunc, nt = kw["eos_id"], kw["truncate_max_length"], kw.get("num_threads", 1)
    add_eos = kw["append_eos"] and eos_id is not None
    cap = (trunc - 1 if add_eos else trunc) if trunc is not None else None

    def _enc(batch: list[str]) -> list[list[int]]:
        out = []
        for e in backend.encode_batch(batch, add_special_tokens=False):
            tail = [int(eos_id)] if add_eos else []  # type: ignore[arg-type]
            if ids := [*(e.ids[:cap] if (cap is not None and len(e.ids) > cap) else e.ids), *tail]:
                out.append(ids)
        return out

    w = max(1, min(nt, len(texts), 64))
    if not texts or w <= 1 or len(texts) < 64:
        rows = _enc(texts) if texts else []
    else:
        s = (len(texts) + w - 1) // w
        with ThreadPoolExecutor(max_workers=w) as pool:
            rows = [r for p in pool.map(_enc, [texts[i : i + s] for i in range(0, len(texts), s)]) for r in p]
    ids_col = pa.array(rows, type=pa.list_(pa.int32()))
    cols = (
        [ids_col, pa.array([[1] * len(r) for r in rows], type=pa.list_(pa.int32()))]
        if include_attention_mask
        else [ids_col]
    )
    names = ["input_ids", *(("attention_mask",) if include_attention_mask else ())]
    return pa.Table.from_arrays(cols, names=names), len(rows)
