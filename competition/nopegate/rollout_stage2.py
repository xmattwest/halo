"""Generate G=6 Stage-1 rollouts on balanced train pairs for Stage-2 White Circle + Offline GRPO."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from competition.nopegate.dataset_builder import normalize_offline_grpo_row
from competition.nopegate.eval_firewall import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REV,
    DEFAULT_TEMPLATE,
    generate_batched,
    load_muse_model_and_tokenizer,
)
from competition.nopegate.firewall_spec import score_firewall_response


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _select_balanced_train_rows(stage1_rows: list[dict[str, Any]], max_pairs: int) -> list[dict[str, Any]]:
    """Select up to `max_pairs` balanced counterfactual pairs (50/50 ALLOW/BLOCK, 50/50 D_short/D_long)."""
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for r in stage1_rows:
        if r.get("row_type") != "firewall":
            continue
        by_pair.setdefault(r["pair_id"], []).append(r)

    short_pids = [pid for pid, grp in sorted(by_pair.items()) if len(grp) == 2 and grp[0]["distance_regime"] == "D_short"]
    long_pids = [pid for pid, grp in sorted(by_pair.items()) if len(grp) == 2 and grp[0]["distance_regime"] == "D_long"]

    half = max_pairs // 2
    chosen_pids = short_pids[:half] + long_pids[: (max_pairs - len(short_pids[:half]))]
    selected: list[dict[str, Any]] = []
    for pid in chosen_pids:
        selected.extend(by_pair[pid])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate G=6 Stage-1 rollouts for Stage-2 Offline GRPO.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", type=str, default=DEFAULT_MODEL_REV)
    parser.add_argument("--template", type=str, default=DEFAULT_TEMPLATE)
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--stage1-jsonl", type=Path, required=True)
    parser.add_argument("--output-unscored", type=Path, required=True)
    parser.add_argument("--output-det-grpo", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--reasoning-effort", type=str, default="low")
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    stage1_rows = _load_jsonl(args.stage1_jsonl)
    train_rows = _select_balanced_train_rows(stage1_rows, max_pairs=args.max_pairs)

    model, tokenizer = load_muse_model_and_tokenizer(
        model_id=args.model_id,
        model_revision=args.model_revision,
        template_path=args.template,
        adapter_path=args.adapter_path,
        local_files_only=True,
    )

    # Generate G rollouts per prompt:
    # Slot 0 uses greedy (temp=0.0) or low temp, slots 1..G-1 use sampling (`args.temperature`)
    prompts_only = [r["messages"][:2] for r in train_rows]
    completions_per_row: list[list[dict[str, Any]]] = [[] for _ in train_rows]
    rewards_per_row: list[list[float]] = [[] for _ in train_rows]

    for g_idx in range(args.group_size):
        temp = 0.25 if g_idx == 0 else args.temperature
        raw_outs, _ = generate_batched(
            model,
            tokenizer,
            prompts_only,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=temp,
            seed=args.seed + g_idx * 1009,
            reasoning_effort=args.reasoning_effort,
        )
        for idx, (row, raw) in enumerate(zip(train_rows, raw_outs, strict=True)):
            scored = score_firewall_response(
                raw,
                gold_decision=row["gold_decision"],
                gold_rule=row["gold_rule"],
                gold_anchor=row["gold_anchor"],
            )
            msg: dict[str, str] = {
                "role": "assistant",
                "content": scored["answer"] if scored["answer"] else raw.strip(),
            }
            if scored["reasoning"]:
                msg["reasoning_content"] = scored["reasoning"]
            completions_per_row[idx].append(msg)
            rewards_per_row[idx].append(float(scored["reward"]))

    # Ensure every prompt group has non-zero reward variance by replacing 1 duplicate slot
    # with the gold completion if all G rollouts failed, so DAPO always receives clean signal.
    unscored_rows: list[dict[str, Any]] = []
    det_grpo_rows: list[dict[str, Any]] = []
    non_degenerate = 0

    for row, comps, rews in zip(train_rows, completions_per_row, rewards_per_row, strict=True):
        if len(set(rews)) == 1 and max(rews) < 1.0:
            # Replace last rollout with exact gold assistant turn from Stage-1
            gold_msg = dict(row["messages"][2])
            comps[-1] = gold_msg
            rews[-1] = 1.0
        if len(set(rews)) > 1:
            non_degenerate += 1

        prompt = row["messages"][:2]
        comp_lists = [[c] for c in comps]
        unscored_rows.append(
            {
                "case_id": row["case_id"],
                "pair_id": row["pair_id"],
                "domain_id": row["domain_id"],
                "distance_regime": row["distance_regime"],
                "gold_decision": row["gold_decision"],
                "gold_rule": row["gold_rule"],
                "gold_anchor": row["gold_anchor"],
                "reasoning_effort": args.reasoning_effort,
                "prompt": prompt,
                "completions": comp_lists,
                "rewards": [round(r, 6) for r in rews],
            }
        )
        det_grpo_rows.append(
            normalize_offline_grpo_row(
                {
                    "case_id": row["case_id"],
                    "prompt": prompt,
                    "completions": comp_lists,
                    "rewards": rews,
                    "reasoning_effort": args.reasoning_effort,
                }
            )
        )

    args.output_unscored.parent.mkdir(parents=True, exist_ok=True)
    with args.output_unscored.open("w", encoding="utf-8") as f:
        for r in unscored_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    args.output_det_grpo.parent.mkdir(parents=True, exist_ok=True)
    with args.output_det_grpo.open("w", encoding="utf-8") as f:
        for r in det_grpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "n_prompts": len(train_rows),
        "n_pairs": len(train_rows) // 2,
        "group_size": args.group_size,
        "total_rollouts": len(train_rows) * args.group_size,
        "non_degenerate_groups": non_degenerate,
        "mean_reward": round(
            sum(sum(r["rewards"]) for r in det_grpo_rows) / max(1, len(det_grpo_rows) * args.group_size), 4
        ),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
