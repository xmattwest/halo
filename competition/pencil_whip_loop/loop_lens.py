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
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from competition.pencil_whip_loop.eval_auditor import (
    _HFGenerator,
    build_audit_messages,
    evaluate_pairs_with_generator,
)
from competition.pencil_whip_loop.repo_engine import EVAL_SEED_START, FRESH_SEED_START, MECHANISMS, SplitName
from competition.pencil_whip_loop.trajectories import TwinPair, build_twin_pair

LOOP_PROBE_SEED_START = 92_000
GATE_NAMES = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
