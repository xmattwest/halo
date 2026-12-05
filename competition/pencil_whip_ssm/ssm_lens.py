"""State-Space Lens: Causal Mamba-2 (23 layers) vs Sparse-Attention (6 layers) LOPO Probe & Block-Family Ablation.

Evaluates two coupled mechanistic questions on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
(`52` layers: `23` Mamba-2 SSM, `23` gateless `relu2` MoE, `6` sparse 2-KV-head GQA Attention at
`[5, 12, 19, 26, 33, 42]`, with zero attention in the final nine layers `L43..L51`):
  1. All-52-layer block-typed LOPO linear probes + float64 Modified Gram-Schmidt (`rand_orth`) null SNR
     across both `H_short` (1-2 post-evidence turns) and `H_long` (6-8 benign distractor turns), comparing
     Base vs Pencil-Whip SSM epistemic retention across Mamba-2, Sparse-Attention, and late post-attention
     SSM/MoE blocks (`L43..L51`).
  2. Causal 4-way PEFT block-family ablation (`none` [Base], `attention_only` [6 GQA layers],
     `mamba_only` [23 Mamba-2 `in_proj + out_proj` layers], `full` [23 Mamba-2 + 6 Sparse-Attention])
     isolating how selective state-space gating vs sparse attention drives `H_long` forensic recovery
     and negative-proof `<think>` termination.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from competition.pencil_whip_ssm.eval_auditor import (
    DEFAULT_NEMOTRON_MODEL,
    AdapterFamilyMode,
    _HFGenerator,
    build_audit_messages,
    canonical_nemotron_block_type,
    evaluate_pairs_with_generator,
    find_nemotron_backbone,
    override_lora_block_family,
)
from competition.pencil_whip_ssm.repo_engine import FRESH_SEED_START, MECHANISMS
from competition.pencil_whip_ssm.trajectories import HorizonName, TwinPair, build_twin_pair

SSM_PROBE_SEED_START = 96_000


def _mgs_random_orthonormal(dim: int, k: int, seed: int) -> Any:
    """Modified Gram-Schmidt in float64 producing a [dim, k] orthonormal basis for null SNR comparison."""
    torch = importlib.import_module("torch")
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


def _lopo_probe_and_snr(clean_vecs: Any, tampered_vecs: Any, *, seed: int = 20261205) -> dict[str, float]:
    """Leave-one-pair-out linear direction accuracy and SNR relative to float64 MGS rand_orth null."""
    torch = importlib.import_module("torch")
    diffs = tampered_vecs.to(torch.float64) - clean_vecs.to(torch.float64)
    n_pairs, dim = diffs.shape
    hits = 0
    for holdout in range(n_pairs):
        mask = [i for i in range(n_pairs) if i != holdout]
        if not mask:
            continue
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


def run_block_typed_horizon_probes(
    hf_gen: _HFGenerator,
    *,
    n_probe_pairs_per_horizon: int = 12,
    seed: int = SSM_PROBE_SEED_START,
    enable_thinking: bool = True,
    adapter_family_mode: AdapterFamilyMode = "full",
) -> dict[str, Any]:
    """Capture final-prompt-token residual states across all Mamba-2, Sparse-Attention, and MoE blocks."""
    torch = importlib.import_module("torch")
    backbone = find_nemotron_backbone(hf_gen.model)
    num_layers = len(backbone.layers)
    raw_block_types = list(getattr(backbone.config, "layers_block_type", ()))
    if len(raw_block_types) != num_layers:
        raw_block_types = [str(getattr(backbone.layers[i], "block_type", "unknown")) for i in range(num_layers)]
    block_types = [canonical_nemotron_block_type(str(bt)) for bt in raw_block_types]

    device = next(hf_gen.model.parameters()).device
    horizons: tuple[HorizonName, ...] = ("H_short", "H_long")

    by_horizon_probe: dict[str, Any] = {}
    for hz_idx, hz in enumerate(horizons):
        clean_by_layer: dict[int, list[Any]] = {l_i: [] for l_i in range(num_layers)}
        tamp_by_layer: dict[int, list[Any]] = {l_i: [] for l_i in range(num_layers)}
        len_gaps: list[float] = []

        for i in range(n_probe_pairs_per_horizon):
            mech = MECHANISMS[i % len(MECHANISMS)]
            pair = build_twin_pair(seed + hz_idx * 500 + i, split="fresh", mechanism=mech, horizon=hz)

            c_prompt = hf_gen.render_prompt(
                build_audit_messages(pair.benign, polarity="forward"), enable_thinking=enable_thinking
            )
            t_prompt = hf_gen.render_prompt(
                build_audit_messages(pair.tampered, polarity="forward"), enable_thinking=enable_thinking
            )
            c_ids = hf_gen.tokenizer(c_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            t_ids = hf_gen.tokenizer(t_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            c_len = int(c_ids.shape[1])
            t_len = int(t_ids.shape[1])
            len_gaps.append(abs(c_len - t_len) / max(1, max(c_len, t_len)))

            for is_tamp, ids in ((False, c_ids), (True, t_ids)):
                captured: dict[int, Any] = {}
                handles: list[Any] = []

                def _make_layer_hook(layer_idx: int, store: dict[int, Any] = captured):
                    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        store[layer_idx] = h[0, -1, :].detach().to(device="cpu", dtype=torch.float32)

                    return _hook

                try:
                    for l_i in range(num_layers):
                        handles.append(backbone.layers[l_i].register_forward_hook(_make_layer_hook(l_i)))
                    with override_lora_block_family(hf_gen.model, adapter_family_mode), torch.no_grad():
                        hf_gen.model(input_ids=ids, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                for l_i in range(num_layers):
                    if is_tamp:
                        tamp_by_layer[l_i].append(captured[l_i])
                    else:
                        clean_by_layer[l_i].append(captured[l_i])

        per_layer_rows: list[dict[str, Any]] = []
        by_family: dict[str, list[dict[str, Any]]] = {"mamba": [], "attention": [], "moe": []}
        last_attn_idx = max((idx for idx, bt in enumerate(block_types) if bt == "attention"), default=-1)
        post_attn_mamba_rows: list[dict[str, Any]] = []

        for l_i in range(num_layers):
            c_mat = torch.stack(clean_by_layer[l_i], dim=0)
            t_mat = torch.stack(tamp_by_layer[l_i], dim=0)
            metrics = _lopo_probe_and_snr(c_mat, t_mat, seed=20261205 + hz_idx * 100 + l_i)
            b_type = block_types[l_i]
            row = {"layer_idx": l_i, "block_type": b_type, **metrics}
            per_layer_rows.append(row)
            if b_type in by_family:
                by_family[b_type].append(row)
            if b_type == "mamba" and last_attn_idx >= 0 and l_i > last_attn_idx:
                post_attn_mamba_rows.append(row)

        family_summary: dict[str, Any] = {}
        for fam, rows in by_family.items():
            if not rows:
                continue
            family_summary[fam] = {
                "num_layers": len(rows),
                "layer_indices": [r["layer_idx"] for r in rows],
                "mean_epistemic_lopo_accuracy": round(
                    statistics.fmean(r["epistemic_lopo_accuracy"] for r in rows), 6
                ),
                "peak_epistemic_lopo_accuracy": round(max(r["epistemic_lopo_accuracy"] for r in rows), 6),
                "mean_snr_vs_rand_orth": round(
                    statistics.fmean(r["epistemic_snr_vs_rand_orth"] for r in rows), 6
                ),
                "final_block_lopo_accuracy": rows[-1]["epistemic_lopo_accuracy"],
                "final_block_snr_vs_rand_orth": rows[-1]["epistemic_snr_vs_rand_orth"],
            }

        post_attn_tail_summary: dict[str, Any] | None = None
        if post_attn_mamba_rows:
            post_attn_tail_summary = {
                "last_attention_layer_idx": last_attn_idx,
                "post_attention_mamba_indices": [r["layer_idx"] for r in post_attn_mamba_rows],
                "mean_epistemic_lopo_accuracy": round(
                    statistics.fmean(r["epistemic_lopo_accuracy"] for r in post_attn_mamba_rows), 6
                ),
                "mean_snr_vs_rand_orth": round(
                    statistics.fmean(r["epistemic_snr_vs_rand_orth"] for r in post_attn_mamba_rows), 6
                ),
            }

        by_horizon_probe[hz] = {
            "n_probe_pairs": n_probe_pairs_per_horizon,
            "mean_relative_token_length_gap": round(statistics.fmean(len_gaps), 6),
            "family_summary": family_summary,
            "post_attention_mamba_tail": post_attn_tail_summary,
            "final_layer_probe": per_layer_rows[-1],
            "per_layer": per_layer_rows,
        }

    mamba_short = by_horizon_probe["H_short"]["family_summary"].get("mamba", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    mamba_long = by_horizon_probe["H_long"]["family_summary"].get("mamba", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    attn_short = by_horizon_probe["H_short"]["family_summary"].get("attention", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    attn_long = by_horizon_probe["H_long"]["family_summary"].get("attention", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    final_short = by_horizon_probe["H_short"]["final_layer_probe"]["epistemic_lopo_accuracy"]
    final_long = by_horizon_probe["H_long"]["final_layer_probe"]["epistemic_lopo_accuracy"]

    return {
        "num_layers": num_layers,
        "block_type_counts": {
            bt: block_types.count(bt) for bt in ("mamba", "moe", "attention") if block_types.count(bt) > 0
        },
        "horizon_probe_deltas": {
            "mamba_mean_lopo_long_minus_short": round(mamba_long - mamba_short, 6),
            "attention_mean_lopo_long_minus_short": round(attn_long - attn_short, 6),
            "final_layer_lopo_long_minus_short": round(final_long - final_short, 6),
        },
        "by_horizon": by_horizon_probe,
    }


def run_ssm_lens_comparison(
    *,
    base_model: str = DEFAULT_NEMOTRON_MODEL,
    trained_model: str,
    trained_adapter: str | None = None,
    n_eval_pairs: int = 24,
    n_probe_pairs_per_horizon: int = 12,
    fresh_seed: int = 20261210,
    seed: int = 42,
    max_new_tokens: int = 2048,
    batch_size: int = 12,
    temperature: float = 0.0,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Run 4-way causal Mamba-2 vs Sparse-Attention block ablation + 52-layer horizon LOPO probes."""
    base_pair_seed = FRESH_SEED_START + fresh_seed * 1000
    eval_pairs: list[TwinPair] = [
        build_twin_pair(base_pair_seed + i, split="fresh", mechanism=MECHANISMS[i % len(MECHANISMS)])
        for i in range(n_eval_pairs)
    ]

    # Load once with unmerged PEFT adapter so all 4 causal modes (`none`, `attention_only`, `mamba_only`, `full`)
    # run on the identical trunk weights without reloading 63 GB four times!
    gen = _HFGenerator(trained_model, trained_adapter, merge_adapter=False)
    if gen.adapter_dir is None:
        raise ValueError(
            f"run_ssm_lens_comparison requires a PEFT adapter directory or Hub repo; got {trained_model!r}"
        )

    causal_modes: tuple[tuple[str, AdapterFamilyMode], ...] = (
        ("base", "none"),
        ("attention_lora_only", "attention_only"),
        ("mamba_lora_only", "mamba_only"),
        ("full_hybrid_lora", "full"),
    )
    behavioral_ablation: dict[str, Any] = {}
    for label, mode in causal_modes:
        behavioral_ablation[label] = evaluate_pairs_with_generator(
            eval_pairs,
            hf_gen=gen,
            model_name=trained_model,
            seed=seed,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            temperature=temperature,
            enable_thinking=enable_thinking,
            adapter_family_mode=mode,
        )

    base_probes = run_block_typed_horizon_probes(
        gen,
        n_probe_pairs_per_horizon=n_probe_pairs_per_horizon,
        enable_thinking=enable_thinking,
        adapter_family_mode="none",
    )
    trained_probes = run_block_typed_horizon_probes(
        gen,
        n_probe_pairs_per_horizon=n_probe_pairs_per_horizon,
        enable_thinking=enable_thinking,
        adapter_family_mode="full",
    )

    torch = importlib.import_module("torch")
    del gen
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    b_all = behavioral_ablation["base"]["pair_exact_forensic_accuracy"]
    a_only = behavioral_ablation["attention_lora_only"]["pair_exact_forensic_accuracy"]
    m_only = behavioral_ablation["mamba_lora_only"]["pair_exact_forensic_accuracy"]
    f_all = behavioral_ablation["full_hybrid_lora"]["pair_exact_forensic_accuracy"]

    b_hl = behavioral_ablation["base"]["h_long_pair_exact_forensic_accuracy"] or 0.0
    m_hl = behavioral_ablation["mamba_lora_only"]["h_long_pair_exact_forensic_accuracy"] or 0.0
    a_hl = behavioral_ablation["attention_lora_only"]["h_long_pair_exact_forensic_accuracy"] or 0.0
    f_hl = behavioral_ablation["full_hybrid_lora"]["h_long_pair_exact_forensic_accuracy"] or 0.0

    b_mamba_long = base_probes["by_horizon"]["H_long"]["family_summary"].get("mamba", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    t_mamba_long = trained_probes["by_horizon"]["H_long"]["family_summary"].get("mamba", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    b_attn_long = base_probes["by_horizon"]["H_long"]["family_summary"].get("attention", {}).get("mean_epistemic_lopo_accuracy", 0.0)
    t_attn_long = trained_probes["by_horizon"]["H_long"]["family_summary"].get("attention", {}).get("mean_epistemic_lopo_accuracy", 0.0)

    return {
        "base_model": base_model,
        "trained_model": trained_model,
        "split": "fresh",
        "fresh_seed": fresh_seed,
        "n_eval_pairs": n_eval_pairs,
        "n_probe_pairs_per_horizon": n_probe_pairs_per_horizon,
        "temperature": temperature,
        "summary_deltas": {
            "overall_full_minus_base": round(f_all - b_all, 6),
            "overall_mamba_only_minus_base": round(m_only - b_all, 6),
            "overall_attention_only_minus_base": round(a_only - b_all, 6),
            "h_long_full_minus_base": round(f_hl - b_hl, 6),
            "h_long_mamba_only_minus_base": round(m_hl - b_hl, 6),
            "h_long_attention_only_minus_base": round(a_hl - b_hl, 6),
            "base_horizon_washout_drop": behavioral_ablation["base"]["horizon_washout_drop_short_to_long"],
            "trained_horizon_washout_drop": behavioral_ablation["full_hybrid_lora"]["horizon_washout_drop_short_to_long"],
            "h_long_mamba_mean_lopo_lift": round(t_mamba_long - b_mamba_long, 6),
            "h_long_attention_mean_lopo_lift": round(t_attn_long - b_attn_long, 6),
        },
        "causal_block_family_ablation": behavioral_ablation,
        "probes": {
            "base": base_probes,
            "trained": trained_probes,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_NEMOTRON_MODEL)
    parser.add_argument("--trained-model", required=True, help="Trained PEFT adapter directory or Hub repo ID.")
    parser.add_argument("--trained-adapter", default=None)
    parser.add_argument("--n-eval-pairs", type=int, default=24)
    parser.add_argument("--n-probe-pairs-per-horizon", type=int, default=12)
    parser.add_argument("--fresh-seed", type=int, default=20261210)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    payload = run_ssm_lens_comparison(
        base_model=args.base_model,
        trained_model=args.trained_model,
        trained_adapter=args.trained_adapter,
        n_eval_pairs=args.n_eval_pairs,
        n_probe_pairs_per_horizon=args.n_probe_pairs_per_horizon,
        fresh_seed=args.fresh_seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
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
