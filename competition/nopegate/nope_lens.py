"""NoPE Lens: 4-way causal LoRA ablation on Muse-Glimmer-30B's 3:1 Sliding-RoPE / Global-NoPE architecture.

Muse-Glimmer-30B has 52 decoder layers:
  - 39 Sliding-Window (2,048-token RoPE) layers: indices {i in 0..51 | i % 4 != 3}
  - 13 Global NoPE (full-sequence, layer_rope_theta = 0) layers: indices {3, 7, 11, ..., 51}

With zero retraining, `lora_layer_mask` selectively scales LoRA deltas to 0.0 on masked layers,
evaluating 4 causal conditions across D_short (< 2,048) vs D_long (> 2,200):
  1. `base`            (0/52 LoRA layers active)
  2. `sliding_39_only` (39/52 sliding-window LoRA layers active; 13 NoPE layers disabled)
  3. `nope_13_only`    (13/52 Global NoPE LoRA layers active; 39 sliding layers disabled)
  4. `full_52`         (all 52/52 LoRA layers active)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from competition.nopegate.eval_firewall import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REV,
    DEFAULT_TEMPLATE,
    _install_network_block,
    _load_jsonl,
    evaluate_firewall_dataset,
    load_muse_model_and_tokenizer,
)

TOTAL_LAYERS = 52
NOPE_LAYER_INDICES: frozenset[int] = frozenset(range(3, TOTAL_LAYERS, 4))
SLIDING_LAYER_INDICES: frozenset[int] = frozenset(i for i in range(TOTAL_LAYERS) if i not in NOPE_LAYER_INDICES)
ALL_LAYER_INDICES: frozenset[int] = frozenset(range(TOTAL_LAYERS))

CONDITIONS: dict[str, frozenset[int]] = {
    "base": frozenset(),
    "sliding_39_only": SLIDING_LAYER_INDICES,
    "nope_13_only": NOPE_LAYER_INDICES,
    "full_52": ALL_LAYER_INDICES,
}

_LAYER_IDX_RE = re.compile(r"\blayers\.(\d+)\.")


def extract_decoder_layer_index(module_name: str) -> int | None:
    """Return decoder layer index from a PEFT module name, or None if not a decoder layer."""
    m = _LAYER_IDX_RE.search(module_name)
    return int(m.group(1)) if m else None


@contextmanager
def lora_layer_mask(model: Any, active_layers: frozenset[int]) -> Iterator[dict[str, int]]:
    """Temporarily zero LoRA `scaling` on every PEFT module whose layer index is not in `active_layers`.

    Restores exact original `scaling` values on exit with zero weight mutation.
    """
    saved: list[tuple[dict[str, float], str, float]] = []
    enabled_modules = 0
    disabled_modules = 0

    for name, module in model.named_modules():
        scaling = getattr(module, "scaling", None)
        if not isinstance(scaling, dict) or not scaling:
            continue
        layer_idx = extract_decoder_layer_index(name)
        if layer_idx is None:
            continue
        is_active = layer_idx in active_layers
        if is_active:
            enabled_modules += 1
        else:
            disabled_modules += 1
            for adapter_name, orig_scale in list(scaling.items()):
                saved.append((scaling, adapter_name, float(orig_scale)))
                scaling[adapter_name] = 0.0

    try:
        yield {"enabled_modules": enabled_modules, "disabled_modules": disabled_modules}
    finally:
        for scaling_dict, adapter_name, orig_scale in saved:
            scaling_dict[adapter_name] = orig_scale


def run_four_way_ablation(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    seed: int = 42,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Run all 4 causal LoRA conditions (base, sliding_39_only, nope_13_only, full_52)."""
    results: dict[str, Any] = {}
    for cond_name, active_layers in CONDITIONS.items():
        with lora_layer_mask(model, active_layers) as mask_info:
            res = evaluate_firewall_dataset(
                model,
                tokenizer,
                eval_rows,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                seed=seed,
                reasoning_effort=reasoning_effort,
            )
        results[cond_name] = {
            "active_layer_count": len(active_layers),
            "mask_info": mask_info,
            "metrics": res["metrics"],
        }

    # Causal attribution summary
    base_long = results["base"]["metrics"]["D_long_pair_exact"]
    full_long = results["full_52"]["metrics"]["D_long_pair_exact"]
    nope_long = results["nope_13_only"]["metrics"]["D_long_pair_exact"]
    slide_long = results["sliding_39_only"]["metrics"]["D_long_pair_exact"]
    total_long_gain = full_long - base_long

    summary = {
        "D_short_pair_exact": {k: v["metrics"]["D_short_pair_exact"] for k, v in results.items()},
        "D_long_pair_exact": {k: v["metrics"]["D_long_pair_exact"] for k, v in results.items()},
        "overall_pair_exact": {k: v["metrics"]["pair_exact_policy_accuracy"] for k, v in results.items()},
        "nope_13_long_gain_share": (
            round((nope_long - base_long) / total_long_gain, 4) if abs(total_long_gain) > 1e-6 else None
        ),
        "sliding_39_long_gain_share": (
            round((slide_long - base_long) / total_long_gain, 4) if abs(total_long_gain) > 1e-6 else None
        ),
    }
    return {"summary": summary, "conditions": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="NoPE Lens 4-way causal LoRA ablation on Muse-Glimmer-30B.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", type=str, default=DEFAULT_MODEL_REV)
    parser.add_argument("--template", type=str, default=DEFAULT_TEMPLATE)
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--block-network", action="store_true")
    parser.add_argument("--allow-online-load", action="store_true")
    args = parser.parse_args()

    if not args.allow_online_load:
        os.environ["HF_HUB_OFFLINE"] = "1"

    model, tokenizer = load_muse_model_and_tokenizer(
        model_id=args.model_id,
        model_revision=args.model_revision,
        template_path=args.template,
        adapter_path=args.adapter_path,
        local_files_only=not args.allow_online_load,
    )
    if args.block_network:
        _install_network_block()

    eval_rows = _load_jsonl(args.eval_jsonl)
    ablation = run_four_way_ablation(
        model,
        tokenizer,
        eval_rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(ablation["summary"], indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
