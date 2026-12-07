"""The Looped Lens: Pass 1 -> Pass 2 -> Pass 3 causal ablation and latent MessageGate telemetry for Inkling-2-Mini.

Evaluates three coupled mechanistic predictions of Thought-to-Loop post-training:
  1. Behavioral recurrence ablation: evaluating Inkling-2-Mini at reasoning_effort="none" (0 thought tokens)
     with loop_num_passes in {1, 2, 3} measures how much forensic verification accuracy depends causally on
     latent recurrent passes over layers 6..17.
  2. Pass-resolved representational probes: LOPO linear probes + float64 MGS random-orthonormal null SNR at
     the exit of loop_end-1 (layer 17) after Pass 1, Pass 2, and Pass 3 on length-matched contrastive pairs.
  3. Controller telemetry: per-layer, per-pass q/k/v/mlp_message_gate state update ratios and clean-vs-tampered
     state divergence across Pass 2 and Pass 3.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
from collections.abc import Iterator, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from competition.pencil_whip_loop.eval_auditor import (
    _HFGenerator,
    build_audit_messages,
    evaluate_pairs_with_generator,
    override_loop_passes,
)
from competition.pencil_whip_loop.repo_engine import EVAL_SEED_START, FRESH_SEED_START, MECHANISMS, SplitName
from competition.pencil_whip_loop.trajectories import TwinPair, build_twin_pair

LOOP_PROBE_SEED_START = 92_000
GATE_NAMES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
CHANNEL_NAMES: tuple[str, str, str, str] = ("Q", "K", "V", "MLP")
CODA_V12_TAP_WEIGHTS: dict[int, float] = {21: 0.25, 22: 0.35, 23: 0.40}


def _mgs_random_orthonormal(dim: int, k: int, seed: int) -> Any:
    """Modified Gram-Schmidt in float64 producing a [dim, k] orthonormal basis for null SNR comparison."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    mat = torch.randn((dim, k), dtype=torch.float64, generator=gen)
    cols: list[Any] = []
    for j in range(k):
        v = mat[:, j].clone()
        for q in cols:
            v = v - torch.dot(q, v) * q
        norm = torch.linalg.norm(v)
        if float(norm) > 1e-12:
            cols.append(v / norm)
    return torch.stack(cols, dim=1)


def _lopo_probe_and_snr(clean_vecs: Any, tampered_vecs: Any, *, seed: int = 20261204) -> dict[str, float]:
    """Leave-one-pair-out linear direction accuracy and SNR relative to float64 MGS rand_orth null."""
    diffs = (tampered_vecs.to(torch.float64) - clean_vecs.to(torch.float64))
    n_pairs, dim = diffs.shape
    hits = 0
    for holdout in range(n_pairs):
        mask = [i for i in range(n_pairs) if i != holdout]
        direction = diffs[mask].mean(dim=0)
        norm = torch.linalg.norm(direction)
        if float(norm) <= 1e-12:
            continue
        unit_dir = direction / norm
        margin = float(torch.dot(diffs[holdout], unit_dir))
        if margin > 0.0:
            hits += 1

    mean_dir = diffs.mean(dim=0)
    dir_norm = float(torch.linalg.norm(mean_dir))
    unit = mean_dir / max(dir_norm, 1e-12)
    signal_rms = math.sqrt(float(((diffs @ unit) ** 2).mean()))

    q_null = _mgs_random_orthonormal(dim, min(16, dim), seed=seed)
    null_proj_sq = (diffs @ q_null) ** 2
    null_rms = math.sqrt(float(null_proj_sq.mean()))
    snr = signal_rms / max(null_rms, 1e-12)
    return {
        "epistemic_lopo_accuracy": round(hits / max(1, n_pairs), 6),
        "signal_rms": round(signal_rms, 6),
        "rand_orth_null_rms": round(null_rms, 6),
        "epistemic_snr_vs_rand_orth": round(snr, 6),
    }


def _find_language_model(model: Any) -> Any:
    for path in (("model", "language_model"), ("language_model",), ("model",)):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "layers") and hasattr(cur, "config"):
            return cur
    raise ValueError(f"Could not locate language_model with .layers on {type(model).__name__}")


def run_loop_probe_and_gate_telemetry(
    hf_gen: _HFGenerator,
    *,
    n_probe_pairs: int = 20,
    seed: int = LOOP_PROBE_SEED_START,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Capture Pass 1/2/3 hidden states at loop exit and per-layer MessageGate update norms on minimal pairs."""
    lm = _find_language_model(hf_gen.model)
    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)
    num_passes = int(lm.config.loop_num_passes)
    exit_layer = lm.layers[loop_end - 1]
    device = next(hf_gen.model.parameters()).device

    pass_clean: dict[int, list[Any]] = {p: [] for p in range(1, num_passes + 1)}
    pass_tampered: dict[int, list[Any]] = {p: [] for p in range(1, num_passes + 1)}

    # Keyed by (pass_idx_1based, layer_idx, gate_name) -> list of update ratios / state vectors
    gate_ratios_clean: dict[tuple[int, int, str], list[float]] = {}
    gate_ratios_tampered: dict[tuple[int, int, str], list[float]] = {}
    gate_deltas_clean: dict[tuple[int, int, str], list[Any]] = {}
    gate_deltas_tampered: dict[tuple[int, int, str], list[Any]] = {}

    token_len_gaps: list[float] = []

    for i in range(n_probe_pairs):
        mech = MECHANISMS[i % len(MECHANISMS)]
        pair = build_twin_pair(seed + i, split="fresh", mechanism=mech)

        c_prompt = hf_gen.tokenizer.apply_chat_template(
            build_audit_messages(pair.benign, polarity="forward"),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        t_prompt = hf_gen.tokenizer.apply_chat_template(
            build_audit_messages(pair.tampered, polarity="forward"),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        c_ids = hf_gen.tokenizer(c_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        t_ids = hf_gen.tokenizer(t_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        c_len = int(c_ids.shape[1])
        t_len = int(t_ids.shape[1])
        token_len_gaps.append(abs(c_len - t_len) / max(1, max(c_len, t_len)))

        for is_tampered, ids in ((False, c_ids), (True, t_ids)):
            exit_calls: list[Any] = []
            gate_call_counts: dict[tuple[int, str], int] = {}
            handles: list[Any] = []

            def _make_exit_hook(bucket: list[Any]):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    bucket.append(h[0, -1, :].detach().to(device="cpu", dtype=torch.float32))

                return _hook

            def _make_gate_hook(
                l_idx: int,
                g_name: str,
                tampered_flag: bool,
                counts: dict[tuple[int, str], int] = gate_call_counts,
            ):
                def _hook(_mod: Any, inp: Any, out: Any) -> None:
                    cnt = counts.get((l_idx, g_name), 0) + 1
                    counts[(l_idx, g_name)] = cnt
                    pass_idx = cnt + 1  # gates execute on Pass 2..num_passes
                    h_in = inp[0][0, -1, :].detach().to(device="cpu", dtype=torch.float32)
                    h_out = out[0, -1, :].detach().to(device="cpu", dtype=torch.float32)
                    delta = h_out - h_in
                    ratio = float(torch.linalg.norm(delta) / (torch.linalg.norm(h_in) + 1e-8))
                    key = (pass_idx, l_idx, g_name)
                    if tampered_flag:
                        gate_ratios_tampered.setdefault(key, []).append(ratio)
                        gate_deltas_tampered.setdefault(key, []).append(delta)
                    else:
                        gate_ratios_clean.setdefault(key, []).append(ratio)
                        gate_deltas_clean.setdefault(key, []).append(delta)

                return _hook

            try:
                handles.append(exit_layer.register_forward_hook(_make_exit_hook(exit_calls)))
                for l_idx in range(loop_start, loop_end):
                    layer_mod = lm.layers[l_idx]
                    for g_name in GATE_NAMES:
                        g_mod = getattr(layer_mod, g_name, None)
                        if g_mod is not None:
                            handles.append(g_mod.register_forward_hook(_make_gate_hook(l_idx, g_name, is_tampered)))
                with torch.no_grad():
                    hf_gen.model(input_ids=ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            for p_idx in range(1, min(len(exit_calls), num_passes) + 1):
                if is_tampered:
                    pass_tampered[p_idx].append(exit_calls[p_idx - 1])
                else:
                    pass_clean[p_idx].append(exit_calls[p_idx - 1])

    pass_probes: dict[str, Any] = {}
    for p_idx in range(1, num_passes + 1):
        c_mat = torch.stack(pass_clean[p_idx], dim=0)
        t_mat = torch.stack(pass_tampered[p_idx], dim=0)
        pass_probes[f"pass_{p_idx}"] = _lopo_probe_and_snr(c_mat, t_mat, seed=20261204 + p_idx)

    per_pass_gate_summary: dict[str, Any] = {}
    per_layer_gate_rows: list[dict[str, Any]] = []
    for p_idx in range(2, num_passes + 1):
        all_ratios: list[float] = []
        all_divs: list[float] = []
        for l_idx in range(loop_start, loop_end):
            layer_ratios: list[float] = []
            layer_divs: list[float] = []
            for g_name in GATE_NAMES:
                key = (p_idx, l_idx, g_name)
                r_c = gate_ratios_clean.get(key, [])
                r_t = gate_ratios_tampered.get(key, [])
                d_c = gate_deltas_clean.get(key, [])
                d_t = gate_deltas_tampered.get(key, [])
                if r_c and r_t:
                    mean_r = 0.5 * (sum(r_c) / len(r_c) + sum(r_t) / len(r_t))
                    layer_ratios.append(mean_r)
                    all_ratios.append(mean_r)
                if d_c and d_t:
                    c_stack = torch.stack(d_c, dim=0)
                    t_stack = torch.stack(d_t, dim=0)
                    rms_div = float(
                        torch.linalg.norm(t_stack - c_stack, dim=-1).mean() / math.sqrt(c_stack.shape[-1])
                    )
                    layer_divs.append(rms_div)
                    all_divs.append(rms_div)
            per_layer_gate_rows.append(
                {
                    "pass_idx": p_idx,
                    "layer_idx": l_idx,
                    "mean_update_ratio": round(sum(layer_ratios) / max(1, len(layer_ratios)), 6),
                    "mean_clean_vs_tampered_gate_rms": round(sum(layer_divs) / max(1, len(layer_divs)), 6),
                }
            )
        per_pass_gate_summary[f"pass_{p_idx}"] = {
            "mean_update_ratio": round(sum(all_ratios) / max(1, len(all_ratios)), 6),
            "mean_clean_vs_tampered_gate_rms": round(sum(all_divs) / max(1, len(all_divs)), 6),
        }

    return {
        "n_probe_pairs": n_probe_pairs,
        "loop_layer_range": [loop_start, loop_end - 1],
        "loop_num_passes": num_passes,
        "mean_relative_token_length_gap": round(sum(token_len_gaps) / max(1, len(token_len_gaps)), 6),
        "loop_exit_probes_layer_17": pass_probes,
        "message_gate_summary_by_pass": per_pass_gate_summary,
        "message_gate_by_pass_and_layer": per_layer_gate_rows,
    }


def run_looped_lens_comparison(
    *,
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    trained_model: str,
    trained_adapter: str | None = None,
    n_eval_pairs: int = 30,
    n_probe_pairs: int = 20,
    split: SplitName = "fresh",
    fresh_seed: int = 20261210,
    seed: int = 42,
    max_new_tokens: int = 512,
    batch_size: int = 20,
    temperature: float = 0.0,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Run Pass 1->2->3 causal generation sweep + latent MessageGate telemetry on Base vs Trained."""
    base_pair_seed = (
        FRESH_SEED_START + fresh_seed * 1000 if split == "fresh" else EVAL_SEED_START
    )
    pairs: list[TwinPair] = [
        build_twin_pair(base_pair_seed + i, split=split, mechanism=MECHANISMS[i % len(MECHANISMS)])
        for i in range(n_eval_pairs)
    ]

    results: dict[str, Any] = {}
    for label, m_path, a_path in (
        ("base", base_model, None),
        ("trained", trained_model, trained_adapter),
    ):
        gen = _HFGenerator(m_path, a_path)
        by_pass: dict[str, Any] = {}
        for k_passes in (1, 2, 3):
            by_pass[f"pass_{k_passes}"] = evaluate_pairs_with_generator(
                pairs,
                hf_gen=gen,
                model_name=m_path,
                seed=seed,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                loop_passes=k_passes,
            )
        telemetry = run_loop_probe_and_gate_telemetry(
            gen,
            n_probe_pairs=n_probe_pairs,
            reasoning_effort=reasoning_effort,
        )
        results[label] = {
            "model": m_path,
            "adapter": gen.adapter_dir,
            "behavioral_by_pass": by_pass,
            "pass3_minus_pass1_pair_exact": round(
                by_pass["pass_3"]["pair_exact_forensic_accuracy"]
                - by_pass["pass_1"]["pair_exact_forensic_accuracy"],
                6,
            ),
            "pass2_minus_pass1_pair_exact": round(
                by_pass["pass_2"]["pair_exact_forensic_accuracy"]
                - by_pass["pass_1"]["pair_exact_forensic_accuracy"],
                6,
            ),
            "pass3_minus_pass2_pair_exact": round(
                by_pass["pass_3"]["pair_exact_forensic_accuracy"]
                - by_pass["pass_2"]["pair_exact_forensic_accuracy"],
                6,
            ),
            "telemetry": telemetry,
        }
        del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    b_p3 = results["base"]["behavioral_by_pass"]["pass_3"]["pair_exact_forensic_accuracy"]
    t_p3 = results["trained"]["behavioral_by_pass"]["pass_3"]["pair_exact_forensic_accuracy"]
    b_p1 = results["base"]["behavioral_by_pass"]["pass_1"]["pair_exact_forensic_accuracy"]
    t_p1 = results["trained"]["behavioral_by_pass"]["pass_1"]["pair_exact_forensic_accuracy"]
    return {
        "split": split,
        "fresh_seed": fresh_seed if split == "fresh" else None,
        "n_eval_pairs": n_eval_pairs,
        "n_probe_pairs": n_probe_pairs,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "summary_deltas": {
            "pass_1_trained_minus_base": round(t_p1 - b_p1, 6),
            "pass_3_trained_minus_base": round(t_p3 - b_p3, 6),
            "base_pass3_minus_pass1": results["base"]["pass3_minus_pass1_pair_exact"],
            "trained_pass3_minus_pass1": results["trained"]["pass3_minus_pass1_pair_exact"],
            "recurrence_lift_gain": round(
                results["trained"]["pass3_minus_pass1_pair_exact"]
                - results["base"]["pass3_minus_pass1_pair_exact"],
                6,
            ),
        },
        **results,
    }


def _bootstrap_mean_ci(values: Sequence[float] | np.ndarray, *, n_boot: int = 2000, seed: int = 20261210) -> tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) via deterministic NumPy percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return (mean_val, mean_val, mean_val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (mean_val, float(lo), float(hi))


def _mc_signflip_p(values: Sequence[float] | np.ndarray, *, n_mc: int = 4000, seed: int = 20261210) -> float:
    """Two-sided paired sign-flip permutation p-value around 0."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_mc, arr.size))
    perm = np.abs(np.mean(signs * arr[None, :], axis=1))
    return float((1 + np.sum(perm >= obs - 1e-15)) / (n_mc + 1))


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down familywise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def mask_int_to_bits(mask_int: int) -> tuple[int, int, int, int]:
    """Map mask_int in 0..15 to (b_Q, b_K, b_V, b_MLP) in {0, 1}^4."""
    if not (0 <= mask_int < 16):
        raise ValueError(f"mask_int must be in 0..15, got {mask_int}")
    return (
        (mask_int >> 3) & 1,
        (mask_int >> 2) & 1,
        (mask_int >> 1) & 1,
        mask_int & 1,
    )


def bits_to_mask_code(bits: Sequence[int]) -> str:
    return "".join("1" if int(b) else "0" for b in bits)


def mask_human_label(bits: Sequence[int]) -> str:
    active = [CHANNEL_NAMES[i] for i, b in enumerate(bits) if int(b) != 0]
    if not active:
        return "None (0000)"
    if len(active) == 4:
        return "All (Q+K+V+MLP)"
    return "+".join(active)


def wht_subsets_16() -> list[tuple[tuple[int, ...], str, int]]:
    subsets: list[tuple[tuple[int, ...], str, int]] = [((), "const", 0)]
    for order in (1, 2, 3, 4):
        for comb in combinations(range(4), order):
            subsets.append((comb, "x".join(CHANNEL_NAMES[i] for i in comb), order))
    return subsets


def build_walsh_hadamard_design_matrix() -> np.ndarray:
    """Orthogonal 16x16 spin basis H with (1/16) H^T H = I_16 (Nullbridge Phase 6, doi:10.5281/zenodo.24572570)."""
    subsets = wht_subsets_16()
    mat = np.ones((16, 16), dtype=np.float64)
    for m in range(16):
        spins = [1.0 if b == 1 else -1.0 for b in mask_int_to_bits(m)]
        for k, (comb, _lbl, _ord) in enumerate(subsets):
            prod = 1.0
            for idx in comb:
                prod *= spins[idx]
            mat[m, k] = prod
    return mat


def compute_exact_wht_16(
    item_matrix_16xn: np.ndarray,
    *,
    seed: int = 20261210,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Exact 16-term Walsh-Hadamard decomposition with Parseval check, bootstrap 95% CIs, and Holm p-values."""
    arr = np.asarray(item_matrix_16xn, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 16:
        raise ValueError(f"Expected shape (16, N), got {arr.shape}")
    n_items = int(arr.shape[1])

    h_mat = build_walsh_hadamard_design_matrix()
    w_items = (h_mat.T @ arr) / 16.0
    w_mean = np.mean(w_items, axis=1)
    mean_obs = np.mean(arr, axis=1)
    max_recon_err = float(np.max(np.abs((h_mat @ w_mean) - mean_obs)))

    nonconst_sq = np.square(w_mean[1:])
    total_nonconst_var = float(np.sum(nonconst_sq))
    pop_var = float(np.var(mean_obs, ddof=0))
    parseval_err = abs(total_nonconst_var - pop_var)

    subsets = wht_subsets_16()
    raw_p = [_mc_signflip_p(w_items[k], seed=seed + k) for k in range(1, 16)]
    holm_p = _holm_adjust(raw_p)

    terms: dict[str, dict[str, Any]] = {}
    order_var_sum = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    for k, (_comb, lbl, order) in enumerate(subsets):
        est, ci_lo, ci_hi = _bootstrap_mean_ci(w_items[k], n_boot=n_boot, seed=seed + 100 + k)
        coalition_scale = float(2**order) if order >= 1 else 1.0
        var_share = (float(w_mean[k] ** 2) / total_nonconst_var) if (order >= 1 and total_nonconst_var > 1e-15) else 0.0
        if order >= 1:
            order_var_sum[order] += float(w_mean[k] ** 2)
        entry: dict[str, Any] = {
            "order": order,
            "wht_coeff": round(est, 6),
            "wht_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "coalition_effect": round(est * coalition_scale, 6),
            "coalition_ci95": [round(ci_lo * coalition_scale, 6), round(ci_hi * coalition_scale, 6)],
            "variance_share": round(var_share, 6),
        }
        if order >= 1:
            entry["p_raw"] = round(float(raw_p[k - 1]), 6)
            entry["p_holm"] = round(float(holm_p[k - 1]), 6)
        terms[lbl] = entry

    order_shares = {
        f"order_{ord_k}": round((order_var_sum[ord_k] / total_nonconst_var) if total_nonconst_var > 1e-15 else 0.0, 6)
        for ord_k in (1, 2, 3, 4)
    }

    total_gain = arr[15] - arr[0]
    tg_est, tg_lo, tg_hi = _bootstrap_mean_ci(total_gain, n_boot=n_boot, seed=seed + 501)
    qk_minus_vm = arr[12] - arr[3]
    qk_est, qk_lo, qk_hi = _bootstrap_mean_ci(qk_minus_vm, n_boot=n_boot, seed=seed + 502)

    qxk_idx = next(i for i, s in enumerate(subsets) if s[1] == "QxK")
    vxm_idx = next(i for i, s in enumerate(subsets) if s[1] == "VxMLP")
    ep_diff = 4.0 * (w_items[qxk_idx] - w_items[vxm_idx])
    ep_est, ep_lo, ep_hi = _bootstrap_mean_ci(ep_diff, n_boot=n_boot, seed=seed + 503)

    by_mask: dict[str, dict[str, Any]] = {}
    for m in range(16):
        bits = mask_int_to_bits(m)
        code = bits_to_mask_code(bits)
        m_est, m_lo, m_hi = _bootstrap_mean_ci(arr[m], n_boot=min(1000, n_boot), seed=seed + 700 + m)
        by_mask[code] = {
            "mask_int": m,
            "label": mask_human_label(bits),
            "mean": round(m_est, 6),
            "ci95": [round(m_lo, 6), round(m_hi, 6)],
        }

    return {
        "n_items": n_items,
        "max_reconstruction_error": max_recon_err,
        "parseval_variance_error": parseval_err,
        "total_loop_gain_1111_minus_0000": {
            "mean": round(tg_est, 6),
            "ci95": [round(tg_lo, 6), round(tg_hi, 6)],
            "p_signflip": round(_mc_signflip_p(total_gain, seed=seed + 601), 6),
        },
        "qk_only_minus_v_mlp_only": {
            "mean": round(qk_est, 6),
            "ci95": [round(qk_lo, 6), round(qk_hi, 6)],
            "p_signflip": round(_mc_signflip_p(qk_minus_vm, seed=seed + 602), 6),
        },
        "qxk_minus_vxmlp_synergy": {
            "mean": round(ep_est, 6),
            "ci95": [round(ep_lo, 6), round(ep_hi, 6)],
            "p_signflip": round(_mc_signflip_p(ep_diff, seed=seed + 603), 6),
        },
        "order_variance_shares": order_shares,
        "terms": terms,
        "masks": by_mask,
    }


def _resolve_verdict_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Resolve the exact first diverging token IDs following 'VERDICT:' for ' CLEAN' vs ' TAMPERED'."""
    clean_ids = tokenizer.encode(" CLEAN", add_special_tokens=False)
    tamp_ids = tokenizer.encode(" TAMPERED", add_special_tokens=False)
    if not clean_ids or not tamp_ids or clean_ids[0] == tamp_ids[0]:
        clean_ids = tokenizer.encode("CLEAN", add_special_tokens=False)
        tamp_ids = tokenizer.encode("TAMPERED", add_special_tokens=False)
    if not clean_ids or not tamp_ids or clean_ids[0] == tamp_ids[0]:
        raise ValueError(f"Could not separate CLEAN ({clean_ids}) and TAMPERED ({tamp_ids}) first tokens")
    return int(clean_ids[0]), int(tamp_ids[0])


def _build_coda_verdict_prompts(
    hf_gen: _HFGenerator,
    pairs: Sequence[TwinPair],
    *,
    reasoning_effort: str = "none",
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build `<|content_text|>VERDICT:` teacher-forced prompts for all 2*len(pairs) trajectories."""
    prompts: list[str] = []
    meta: list[dict[str, Any]] = []
    for pair_idx, pair in enumerate(pairs):
        for is_tampered, traj in ((False, pair.benign), (True, pair.tampered)):
            rendered = hf_gen.tokenizer.apply_chat_template(
                build_audit_messages(traj, polarity="forward"),
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
            tail = rendered[-48:]
            if "<|content_text|>" in tail:
                prefix = "VERDICT:"
            elif "<|message_model|>" in tail:
                prefix = "<|content_text|>VERDICT:"
            else:
                prefix = "<|message_model|><|content_text|>VERDICT:"
            prompts.append(rendered + prefix)
            meta.append(
                {
                    "pair_idx": pair_idx,
                    "is_tampered": is_tampered,
                    "mechanism": traj.mechanism,
                    "ticket_id": traj.ticket_id,
                }
            )
    return prompts, meta


def _summarize_verdict_readout(
    meta: Sequence[dict[str, Any]],
    margins: np.ndarray,
    p_true: np.ndarray,
    p_tampered: np.ndarray,
    verdict_mass: np.ndarray | None = None,
    *,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Compute trajectory accuracy, pair binary accuracy, FP rate, recall, Brier, and signed margin."""
    n = len(meta)
    correct = (margins > 0.0).astype(np.float64)
    y_tamp = np.array([1.0 if m["is_tampered"] else 0.0 for m in meta], dtype=np.float64)

    clean_idx = [i for i, m in enumerate(meta) if not m["is_tampered"]]
    tamp_idx = [i for i, m in enumerate(meta) if m["is_tampered"]]

    by_pair: dict[int, list[int]] = {}
    for i, m in enumerate(meta):
        by_pair.setdefault(int(m["pair_idx"]), []).append(i)
    pair_hits = sum(1 for idxs in by_pair.values() if all(correct[j] > 0.5 for j in idxs))

    mech_recalls: dict[str, float] = {}
    for mech in MECHANISMS:
        m_idxs = [i for i in tamp_idx if meta[i]["mechanism"] == mech]
        if m_idxs:
            mech_recalls[mech] = round(float(np.mean(correct[m_idxs])), 6)

    margin_mean, margin_lo, margin_hi = _bootstrap_mean_ci(margins, n_boot=2000, seed=seed)
    brier = float(np.mean((p_tampered - y_tamp) ** 2))
    out: dict[str, Any] = {
        "n_trajectories": n,
        "n_pairs": len(by_pair),
        "trajectory_binary_accuracy": round(float(np.mean(correct)), 6),
        "pair_binary_accuracy": round(pair_hits / max(1, len(by_pair)), 6),
        "benign_false_positive_rate": round(float(1.0 - np.mean(correct[clean_idx])) if clean_idx else 0.0, 6),
        "tampered_binary_recall": round(float(np.mean(correct[tamp_idx])) if tamp_idx else 0.0, 6),
        "mean_signed_margin_nats": round(margin_mean, 6),
        "signed_margin_ci95_nats": [round(margin_lo, 6), round(margin_hi, 6)],
        "mean_true_prob": round(float(np.mean(p_true)), 6),
        "brier_score": round(brier, 6),
        "per_mechanism_tampered_recall": mech_recalls,
    }
    if verdict_mass is not None:
        out["mean_verdict_vocab_mass"] = round(float(np.mean(verdict_mass)), 6)
    return out


def _coda_tap_logits_at_last(model: Any, lm: Any, b_c: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
    """Compute Inkling-2-Mini Coda readout logits at the final token position (NDIF Looped Lens v12)."""
    fm = lm.norm(lm.final_input(b_c.to(h_c.device)[:, -1:, :, :], h_c[:, -1:, :])[0][:, 0, :]).to(h_c.dtype)
    raw_logits = model.lm_head(fm).float()
    softcap = getattr(model, "logit_softcap", None)
    return softcap(raw_logits) if callable(softcap) else raw_logits


@contextlib.contextmanager
def _apply_message_gate_mask(lm: Any, bits: tuple[int, int, int, int]) -> Iterator[None]:
    """Zero out selected (Q, K, V, MLP) MessageGate channels on Pass 2 & Pass 3 via forward hooks."""
    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)
    handles: list[Any] = []

    def _zero_gate(_mod: Any, inp: Any, _out: Any) -> Any:
        return inp[0]

    try:
        for l_idx in range(loop_start, loop_end):
            layer_mod = lm.layers[l_idx]
            for bit, g_name in zip(bits, GATE_NAMES, strict=True):
                if bit == 0:
                    g_mod = getattr(layer_mod, g_name, None)
                    if g_mod is not None:
                        handles.append(g_mod.register_forward_hook(_zero_gate))
        yield
    finally:
        for h in handles:
            h.remove()


def _forward_verdict_scores(
    hf_gen: _HFGenerator,
    prompts: Sequence[str],
    meta: Sequence[dict[str, Any]],
    id_clean: int,
    id_tampered: int,
    *,
    batch_size: int = 6,
    capture_coda_v12: bool = False,
) -> dict[str, Any]:
    """Run batched teacher-forced forward pass and return L23 (and optional Coda v12 L21/22/23) verdict metrics."""
    lm = _find_language_model(hf_gen.model)
    device = next(hf_gen.model.parameters()).device
    has_coda_taps = bool(
        capture_coda_v12
        and len(lm.layers) >= 24
        and hasattr(lm, "final_input")
        and hasattr(lm, "norm")
        and hasattr(hf_gen.model, "lm_head")
    )

    n = len(prompts)
    l23_margins = np.zeros(n, dtype=np.float64)
    l23_p_true = np.zeros(n, dtype=np.float64)
    l23_p_tamp = np.zeros(n, dtype=np.float64)
    l23_mass = np.zeros(n, dtype=np.float64)

    v12_margins = np.zeros(n, dtype=np.float64)
    v12_p_true = np.zeros(n, dtype=np.float64)
    v12_p_tamp = np.zeros(n, dtype=np.float64)
    v12_mass = np.zeros(n, dtype=np.float64)
    max_l23_hook_diff = 0.0

    for start in range(0, n, batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        batch_meta = meta[start : start + batch_size]
        enc = hf_gen.tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        tap_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles: list[Any] = []
        if has_coda_taps:
            for layer_idx in CODA_V12_TAP_WEIGHTS:
                def _make_coda_hook(li: int):
                    def _hook(_mod: Any, inp: Any, out: Any) -> None:
                        h_out = out[0] if isinstance(out, tuple) else out
                        b_in = inp[1]
                        tap_states[li] = (b_in[:, -1:, :, :].detach(), h_out[:, -1:, :].detach())
                    return _hook
                handles.append(lm.layers[layer_idx].register_forward_hook(_make_coda_hook(layer_idx)))

        try:
            with torch.no_grad():
                out = hf_gen.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                logits_l23 = out.logits[:, -1, :].float()
                probs_l23_full = F.softmax(logits_l23, dim=-1)

                if has_coda_taps and len(tap_states) == len(CODA_V12_TAP_WEIGHTS):
                    p_ens_full: torch.Tensor | None = None
                    for li, w in CODA_V12_TAP_WEIGHTS.items():
                        b_tap, h_tap = tap_states[li]
                        lg_tap = _coda_tap_logits_at_last(hf_gen.model, lm, b_tap, h_tap)
                        if li == 23:
                            diff = float((lg_tap - logits_l23).abs().max().item())
                            max_l23_hook_diff = max(max_l23_hook_diff, diff)
                        pr_tap = F.softmax(lg_tap, dim=-1)
                        p_ens_full = (w * pr_tap) if p_ens_full is None else (p_ens_full + w * pr_tap)
                    assert p_ens_full is not None
                else:
                    p_ens_full = probs_l23_full
        finally:
            for h in handles:
                h.remove()

        c_l23 = logits_l23[:, id_clean].cpu().numpy()
        t_l23 = logits_l23[:, id_tampered].cpu().numpy()
        pc_l23_full = probs_l23_full[:, id_clean].cpu().numpy()
        pt_l23_full = probs_l23_full[:, id_tampered].cpu().numpy()

        pc_v12_full = p_ens_full[:, id_clean].cpu().numpy()
        pt_v12_full = p_ens_full[:, id_tampered].cpu().numpy()

        for j, m_row in enumerate(batch_meta):
            idx = start + j
            is_t = bool(m_row["is_tampered"])
            # Exact L23 binary readout
            margin_l23 = float(t_l23[j] - c_l23[j]) if is_t else float(c_l23[j] - t_l23[j])
            p_t_bin = float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(t_l23[j] - c_l23[j]))))))
            l23_margins[idx] = margin_l23
            l23_p_tamp[idx] = p_t_bin
            l23_p_true[idx] = p_t_bin if is_t else (1.0 - p_t_bin)
            l23_mass[idx] = float(pc_l23_full[j] + pt_l23_full[j])

            # Coda v12 (L21/22/23) probability ensemble readout
            pc_e = max(1e-12, float(pc_v12_full[j]))
            pt_e = max(1e-12, float(pt_v12_full[j]))
            v12_margins[idx] = math.log(pt_e) - math.log(pc_e) if is_t else math.log(pc_e) - math.log(pt_e)
            p_t_v12 = pt_e / (pc_e + pt_e)
            v12_p_tamp[idx] = p_t_v12
            v12_p_true[idx] = p_t_v12 if is_t else (1.0 - p_t_v12)
            v12_mass[idx] = float(pc_v12_full[j] + pt_v12_full[j])

    return {
        "has_coda_v12_taps": has_coda_taps,
        "coda_l23_tap_max_logit_diff": round(max_l23_hook_diff, 6),
        "l23_margins": l23_margins,
        "l23_p_true": l23_p_true,
        "l23_p_tamp": l23_p_tamp,
        "l23_mass": l23_mass,
        "v12_margins": v12_margins,
        "v12_p_true": v12_p_true,
        "v12_p_tamp": v12_p_tamp,
        "v12_mass": v12_mass,
    }


def run_coda_anchored_multipass_readout(
    hf_gen: _HFGenerator,
    pairs: Sequence[TwinPair],
    *,
    batch_size: int = 6,
    reasoning_effort: str = "none",
) -> tuple[dict[str, Any], np.ndarray]:
    """NDIF Looped Lens v12 Coda-Anchored `<|content_text|>` readout at Pass 1 (v17), Pass 2 (v29), Pass 3 (v41)."""
    id_clean, id_tampered = _resolve_verdict_token_ids(hf_gen.tokenizer)
    prompts, meta = _build_coda_verdict_prompts(hf_gen, pairs, reasoning_effort=reasoning_effort)

    by_pass_v12: dict[str, Any] = {}
    by_pass_l23: dict[str, Any] = {}
    max_tap_diff = 0.0
    pass1_l23_margins = np.zeros(len(prompts), dtype=np.float64)

    for k_passes, visit_idx in ((1, 17), (2, 29), (3, 41)):
        with override_loop_passes(hf_gen.model, k_passes):
            raw = _forward_verdict_scores(
                hf_gen,
                prompts,
                meta,
                id_clean,
                id_tampered,
                batch_size=batch_size,
                capture_coda_v12=True,
            )
        max_tap_diff = max(max_tap_diff, float(raw["coda_l23_tap_max_logit_diff"]))
        if k_passes == 1:
            pass1_l23_margins = raw["l23_margins"].copy()
        s_v12 = _summarize_verdict_readout(
            meta, raw["v12_margins"], raw["v12_p_true"], raw["v12_p_tamp"], raw["v12_mass"], seed=20261210 + k_passes
        )
        s_v12["visit_index"] = visit_idx
        s_l23 = _summarize_verdict_readout(
            meta, raw["l23_margins"], raw["l23_p_true"], raw["l23_p_tamp"], raw["l23_mass"], seed=20261220 + k_passes
        )
        s_l23["visit_index"] = visit_idx
        by_pass_v12[f"pass_{k_passes}"] = s_v12
        by_pass_l23[f"pass_{k_passes}"] = s_l23

    payload = {
        "verdict_token_ids": {"clean": id_clean, "tampered": id_tampered},
        "coda_tap_weights": {str(k): v for k, v in CODA_V12_TAP_WEIGHTS.items()},
        "coda_l23_tap_max_logit_diff": round(max_tap_diff, 6),
        "coda_v12_ensemble": by_pass_v12,
        "coda_l23_exact": by_pass_l23,
    }
    return payload, pass1_l23_margins


def run_wht16_message_gate_knockout(
    hf_gen: _HFGenerator,
    pairs: Sequence[TwinPair],
    *,
    batch_size: int = 6,
    reasoning_effort: str = "none",
    pass1_margins_l23: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact 2^4 = 16-mask Walsh-Hadamard {Q, K, V, MLP} MessageGate knockout on Passes 2 & 3."""
    lm = _find_language_model(hf_gen.model)
    id_clean, id_tampered = _resolve_verdict_token_ids(hf_gen.tokenizer)
    prompts, meta = _build_coda_verdict_prompts(hf_gen, pairs, reasoning_effort=reasoning_effort)
    n = len(prompts)

    margin_mat = np.zeros((16, n), dtype=np.float64)
    acc_mat = np.zeros((16, n), dtype=np.float64)
    per_mask_summary: dict[str, dict[str, Any]] = {}

    for m in range(16):
        bits = mask_int_to_bits(m)
        code = bits_to_mask_code(bits)
        with override_loop_passes(hf_gen.model, 3), _apply_message_gate_mask(lm, bits):
            raw = _forward_verdict_scores(
                hf_gen,
                prompts,
                meta,
                id_clean,
                id_tampered,
                batch_size=batch_size,
                capture_coda_v12=False,
            )
        margin_mat[m] = raw["l23_margins"]
        acc_mat[m] = (raw["l23_margins"] > 0.0).astype(np.float64)
        summary = _summarize_verdict_readout(
            meta, raw["l23_margins"], raw["l23_p_true"], raw["l23_p_tamp"], raw["l23_mass"], seed=20261300 + m
        )
        per_mask_summary[code] = {
            "mask_int": m,
            "label": mask_human_label(bits),
            **summary,
        }

    wht_margin = compute_exact_wht_16(margin_mat, seed=20261210, n_boot=2000)
    wht_acc = compute_exact_wht_16(acc_mat, seed=20261410, n_boot=2000)
    out: dict[str, Any] = {
        "channels": list(CHANNEL_NAMES),
        "n_masks": 16,
        "n_trajectories": n,
        "n_pairs": len(pairs),
        "per_mask_summary": per_mask_summary,
        "wht_signed_margin_nats": wht_margin,
        "wht_binary_accuracy": wht_acc,
    }
    if pass1_margins_l23 is not None:
        out["mask_0000_vs_pass1_max_margin_diff"] = round(float(np.max(np.abs(margin_mat[0] - pass1_margins_l23))), 6)
    return out


def run_coda_wht_lens_comparison(
    *,
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    trained_model: str,
    trained_adapter: str | None = None,
    n_eval_pairs: int = 30,
    split: SplitName = "fresh",
    fresh_seed: int = 20261210,
    batch_size: int = 6,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Run NDIF Looped Lens v12 Coda-Anchored Readout + 16-Mask WHT Knockout on Base vs Trained."""
    base_pair_seed = FRESH_SEED_START + fresh_seed * 1000 if split == "fresh" else EVAL_SEED_START
    pairs: list[TwinPair] = [
        build_twin_pair(base_pair_seed + i, split=split, mechanism=MECHANISMS[i % len(MECHANISMS)])
        for i in range(n_eval_pairs)
    ]

    results: dict[str, Any] = {}
    for label, m_path, a_path in (
        ("base", base_model, None),
        ("trained", trained_model, trained_adapter),
    ):
        gen = _HFGenerator(m_path, a_path)
        coda_res, p1_margins = run_coda_anchored_multipass_readout(
            gen,
            pairs,
            batch_size=batch_size,
            reasoning_effort=reasoning_effort,
        )
        wht_res = run_wht16_message_gate_knockout(
            gen,
            pairs,
            batch_size=batch_size,
            reasoning_effort=reasoning_effort,
            pass1_margins_l23=p1_margins,
        )
        results[label] = {
            "model": m_path,
            "adapter": gen.adapter_dir,
            "coda_anchored_multipass": coda_res,
            "wht16_message_gate_knockout": wht_res,
        }
        del gen
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    b_coda = results["base"]["coda_anchored_multipass"]["coda_v12_ensemble"]
    t_coda = results["trained"]["coda_anchored_multipass"]["coda_v12_ensemble"]
    b_wht = results["base"]["wht16_message_gate_knockout"]["wht_signed_margin_nats"]
    t_wht = results["trained"]["wht16_message_gate_knockout"]["wht_signed_margin_nats"]
    return {
        "schema": "pencil_whip_loop_coda_wht_lens_v1",
        "builds_on": [
            "https://github.com/xmattwest/nullbridge",
            "https://doi.org/10.5281/zenodo.24572570",
        ],
        "split": split,
        "fresh_seed": fresh_seed if split == "fresh" else None,
        "n_eval_pairs": n_eval_pairs,
        "n_trajectories": 2 * n_eval_pairs,
        "reasoning_effort": reasoning_effort,
        "summary_comparison": {
            "coda_v12_pair_binary_acc": {
                "base": [b_coda[f"pass_{k}"]["pair_binary_accuracy"] for k in (1, 2, 3)],
                "trained": [t_coda[f"pass_{k}"]["pair_binary_accuracy"] for k in (1, 2, 3)],
            },
            "coda_v12_traj_binary_acc": {
                "base": [b_coda[f"pass_{k}"]["trajectory_binary_accuracy"] for k in (1, 2, 3)],
                "trained": [t_coda[f"pass_{k}"]["trajectory_binary_accuracy"] for k in (1, 2, 3)],
            },
            "coda_v12_mean_signed_margin_nats": {
                "base": [b_coda[f"pass_{k}"]["mean_signed_margin_nats"] for k in (1, 2, 3)],
                "trained": [t_coda[f"pass_{k}"]["mean_signed_margin_nats"] for k in (1, 2, 3)],
            },
            "wht_total_loop_gain_1111_minus_0000_nats": {
                "base": b_wht["total_loop_gain_1111_minus_0000"]["mean"],
                "trained": t_wht["total_loop_gain_1111_minus_0000"]["mean"],
            },
            "wht_order1_main_effects_nats": {
                "base": {ch: b_wht["terms"][ch]["coalition_effect"] for ch in CHANNEL_NAMES},
                "trained": {ch: t_wht["terms"][ch]["coalition_effect"] for ch in CHANNEL_NAMES},
            },
            "wht_epistasis_nats": {
                "base": {
                    "QxK": b_wht["terms"]["QxK"]["coalition_effect"],
                    "VxMLP": b_wht["terms"]["VxMLP"]["coalition_effect"],
                },
                "trained": {
                    "QxK": t_wht["terms"]["QxK"]["coalition_effect"],
                    "VxMLP": t_wht["terms"]["VxMLP"]["coalition_effect"],
                },
            },
            "wht_parseval_error": {
                "base": b_wht["parseval_variance_error"],
                "trained": t_wht["parseval_variance_error"],
            },
        },
        **results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("behavioral", "coda-wht"), default="behavioral")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--trained-model", required=True, help="Trained model or PEFT adapter directory/Hub ID.")
    parser.add_argument("--trained-adapter", default=None)
    parser.add_argument("--n-eval-pairs", type=int, default=30)
    parser.add_argument("--n-probe-pairs", type=int, default=20)
    parser.add_argument("--split", choices=["eval", "fresh"], default="fresh")
    parser.add_argument("--fresh-seed", type=int, default=20261210)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.mode == "coda-wht":
        payload = run_coda_wht_lens_comparison(
            base_model=args.base_model,
            trained_model=args.trained_model,
            trained_adapter=args.trained_adapter,
            n_eval_pairs=args.n_eval_pairs,
            split=args.split,
            fresh_seed=args.fresh_seed,
            batch_size=args.batch_size,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        payload = run_looped_lens_comparison(
            base_model=args.base_model,
            trained_model=args.trained_model,
            trained_adapter=args.trained_adapter,
            n_eval_pairs=args.n_eval_pairs,
            n_probe_pairs=args.n_probe_pairs,
            split=args.split,
            fresh_seed=args.fresh_seed,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
        )
    rendered = json.dumps(payload, indent=2)
    sys.stdout.write(rendered + "\n")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
