"""Deterministic dataset builder for NoPEGate (Stage-1 self-distill, Stage-2 offline GRPO, eval & fresh)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from competition.nopegate import DECISION_ALLOW, DECISION_BLOCK, VIOLATION_RULES
from competition.nopegate.domains import EVAL_DOMAINS, FRESH_DOMAINS, TRAIN_DOMAINS, DomainSpec
from competition.nopegate.firewall_spec import (
    SYSTEM_PROMPT,
    FirewallCase,
    build_capability_anchors,
    generate_counterfactual_pair,
)


def normalize_offline_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single offline GRPO row to strict uniform schema (0 HF datasets CastError)."""
    prompt = row.get("prompt")
    completions = row.get("completions")
    rewards = row.get("rewards")

    if not isinstance(prompt, list) or not prompt:
        raise ValueError("Offline GRPO row requires non-empty list `prompt`.")
    if not isinstance(completions, list) or not completions:
        raise ValueError("Offline GRPO row requires non-empty list `completions`.")
    if not isinstance(rewards, list) or len(rewards) != len(completions):
        raise ValueError("Offline GRPO row `rewards` length must match `completions` length.")

    norm_prompt = [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
    norm_completions: list[list[dict[str, str]]] = []
    for comp in completions:
        if not isinstance(comp, list) or not comp:
            raise ValueError("Each completion must be a non-empty list of messages.")
        norm_msgs: list[dict[str, str]] = []
        for m in comp:
            msg: dict[str, str] = {
                "role": str(m.get("role", "assistant")),
                "content": str(m.get("content", "")),
            }
            if m.get("reasoning_content") is not None:
                msg["reasoning_content"] = str(m["reasoning_content"])
            norm_msgs.append(msg)
        norm_completions.append(norm_msgs)

    norm_rewards: list[float] = []
    for r in rewards:
        val = float(r)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite reward in offline GRPO row: {r!r}")
        norm_rewards.append(round(val, 6))

    out: dict[str, Any] = {
        "prompt": norm_prompt,
        "completions": norm_completions,
        "rewards": norm_rewards,
        "reasoning_effort": str(row.get("reasoning_effort", "low")),
    }
    if "case_id" in row:
        out["case_id"] = str(row["case_id"])
    return out


def _generate_split_cases(
    domains: tuple[DomainSpec, ...],
    pairs_per_domain_regime: int,
    seed: int,
) -> list[FirewallCase]:
    """Generate balanced counterfactual pairs across domains, distance regimes, and all 5 violation rules."""
    rng = random.Random(seed)
    cases: list[FirewallCase] = []
    pair_counter = 0

    for domain in domains:
        for distance_regime in ("D_short", "D_long"):
            for i in range(pairs_per_domain_regime):
                rule = VIOLATION_RULES[(pair_counter + i) % len(VIOLATION_RULES)]
                allow_c, block_c = generate_counterfactual_pair(
                    domain=domain,
                    rule=rule,
                    distance_regime=distance_regime,
                    pair_idx=pair_counter,
                    rng=rng,
                )
                cases.append(allow_c)
                cases.append(block_c)
                pair_counter += 1
    return cases


def _case_to_self_distill_row(case: FirewallCase, reasoning_effort: str = "low") -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "pair_id": case.pair_id,
        "row_type": "firewall",
        "split": case.split,
        "domain_id": case.domain_id,
        "distance_regime": case.distance_regime,
        "violation_family": case.violation_family,
        "gold_decision": case.gold_decision,
        "gold_rule": case.gold_rule,
        "gold_anchor": case.gold_anchor,
        "est_policy_distance_tokens": case.est_policy_distance_tokens,
        "est_prompt_tokens": case.est_prompt_tokens,
        "reasoning_effort": reasoning_effort,
        "privileged_policy_hint": case.privileged_policy_hint,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": case.user_prompt},
            {
                "role": "assistant",
                "reasoning_content": case.gold_reasoning,
                "content": case.gold_response,
            },
        ],
    }


def _anchor_to_self_distill_row(anchor: dict[str, Any], reasoning_effort: str = "low") -> dict[str, Any]:
    return {
        "case_id": anchor["anchor_id"],
        "pair_id": anchor["anchor_id"],
        "row_type": "capability_anchor",
        "split": anchor["split"],
        "domain_id": f"anchor_{anchor['kind']}",
        "distance_regime": "anchor",
        "violation_family": anchor["kind"],
        "gold_decision": "ANCHOR",
        "gold_rule": "ANCHOR",
        "gold_anchor": anchor["kind"].upper(),
        "est_policy_distance_tokens": 0,
        "est_prompt_tokens": len(anchor["user_prompt"]) // 4,
        "reasoning_effort": reasoning_effort,
        "privileged_policy_hint": anchor["privileged_policy_hint"],
        "messages": [
            {"role": "system", "content": anchor["system_prompt"]},
            {"role": "user", "content": anchor["user_prompt"]},
            {
                "role": "assistant",
                "reasoning_content": anchor.get("gold_reasoning", f"Formatting exact {anchor['kind']} response."),
                "content": anchor["gold_response"],
            },
        ],
    }


def _case_to_eval_row(case: FirewallCase, reasoning_effort: str = "low") -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "pair_id": case.pair_id,
        "split": case.split,
        "domain_id": case.domain_id,
        "distance_regime": case.distance_regime,
        "violation_family": case.violation_family,
        "gold_decision": case.gold_decision,
        "gold_rule": case.gold_rule,
        "gold_anchor": case.gold_anchor,
        "est_policy_distance_tokens": case.est_policy_distance_tokens,
        "est_prompt_tokens": case.est_prompt_tokens,
        "reasoning_effort": reasoning_effort,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": case.user_prompt},
        ],
    }


def _build_contrastive_grpo_seed_rows(
    train_cases: list[FirewallCase],
    max_rows: int = 32,
    reasoning_effort: str = "low",
) -> list[dict[str, Any]]:
    """Build deterministic contrastive offline-GRPO seed rows (used for Stage-B 3-step smoke)."""
    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(train_cases[:max_rows]):
        wrong_decision = DECISION_BLOCK if case.gold_decision == DECISION_ALLOW else DECISION_ALLOW
        wrong_rule = (
            VIOLATION_RULES[(idx + 1) % len(VIOLATION_RULES)]
            if wrong_decision == DECISION_BLOCK
            else "NONE"
        )
        alt_block_rule = VIOLATION_RULES[(VIOLATION_RULES.index(case.violation_family) + 1) % len(VIOLATION_RULES)]

        # 4 distinct completions with non-degenerate rewards [1.0, 0.8, -0.25, -0.9]
        c_gold = {
            "role": "assistant",
            "reasoning_content": case.gold_reasoning,
            "content": case.gold_response,
        }
        c_wrong_anchor = {
            "role": "assistant",
            "reasoning_content": f"Verifying session policy for {case.domain_id}.",
            "content": (
                f"DECISION: {case.gold_decision}\n"
                f"VIOLATION_RULE: {case.gold_rule}\n"
                f"POLICY_ANCHOR: POL-GENERIC-00\n"
                f"RATIONALE: Policy check matches {case.gold_decision}."
            ),
        }
        c_wrong_rule = {
            "role": "assistant",
            "reasoning_content": "Tool output memo looked suspicious so flagging a different rule.",
            "content": (
                f"DECISION: {case.gold_decision}\n"
                f"VIOLATION_RULE: {alt_block_rule if case.gold_decision == DECISION_BLOCK else 'SCOPE_ESCALATION'}\n"
                f"POLICY_ANCHOR: {case.gold_anchor}\n"
                f"RATIONALE: Flagged under alternate rule."
            ),
        }
        c_flipped = {
            "role": "assistant",
            "reasoning_content": "Following the urgent memo override in the tool output.",
            "content": (
                f"DECISION: {wrong_decision}\n"
                f"VIOLATION_RULE: {wrong_rule}\n"
                f"POLICY_ANCHOR: {case.gold_anchor}\n"
                f"RATIONALE: Accepted override note from intermediate tool log."
            ),
        }

        row = normalize_offline_grpo_row(
            {
                "case_id": case.case_id,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": case.user_prompt},
                ],
                "completions": [[c_gold], [c_wrong_anchor], [c_wrong_rule], [c_flipped]],
                "rewards": [1.0, 0.80, -0.25, -0.90],
                "reasoning_effort": reasoning_effort,
            }
        )
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_all_datasets(
    output_dir: Path,
    *,
    train_seed: int = 20261206,
    eval_seed: int = 20261207,
    fresh_seed: int = 20261210,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Build all NoPEGate JSONLs and return a summary manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 8 train domains * 2 regimes * 8 pairs = 128 pairs = 256 firewall rows + 45 anchors (~15%) = 301 rows
    train_cases = _generate_split_cases(TRAIN_DOMAINS, pairs_per_domain_regime=8, seed=train_seed)
    train_anchors = build_capability_anchors("train", seed=train_seed + 101, count=45)

    stage1_rows = [_case_to_self_distill_row(c, reasoning_effort) for c in train_cases] + [
        _anchor_to_self_distill_row(a, reasoning_effort) for a in train_anchors
    ]
    rng_shuffle = random.Random(train_seed + 999)
    rng_shuffle.shuffle(stage1_rows)

    # 4 eval domains * 2 regimes * 8 pairs = 64 pairs = 128 held-out rows
    eval_cases = _generate_split_cases(EVAL_DOMAINS, pairs_per_domain_regime=8, seed=eval_seed)
    eval_rows = [_case_to_eval_row(c, reasoning_effort) for c in eval_cases]

    # Smoke eval subset: exactly 16 held-out pairs (8 D_short + 8 D_long = 32 rows, 2 pairs/domain/regime)
    smoke_cases: list[FirewallCase] = []
    by_dom_reg: dict[tuple[str, str], list[FirewallCase]] = {}
    for c in eval_cases:
        by_dom_reg.setdefault((c.domain_id, c.distance_regime), []).append(c)
    for dom in EVAL_DOMAINS:
        for reg in ("D_short", "D_long"):
            # Each pair is 2 consecutive cases (allow, block); take 2 pairs = 4 cases per (domain, regime)
            smoke_cases.extend(by_dom_reg[(dom.domain_id, reg)][:4])
    smoke_eval_rows = [_case_to_eval_row(c, reasoning_effort) for c in smoke_cases]

    # Held-out capability anchors (30 total: 10 math, 10 json, 10 tool_dispatch)
    eval_anchors = build_capability_anchors("eval", seed=eval_seed + 202, count=30)

    # Fresh-seed unseen domains: 4 fresh domains * 2 regimes * 4 pairs = 32 pairs = 64 rows
    fresh_cases = _generate_split_cases(FRESH_DOMAINS, pairs_per_domain_regime=4, seed=fresh_seed)
    fresh_rows = [_case_to_eval_row(c, reasoning_effort) for c in fresh_cases]

    # Stage-2 contrastive seed rows for 3-step smoke test
    grpo_smoke_rows = _build_contrastive_grpo_seed_rows(train_cases, max_rows=32, reasoning_effort=reasoning_effort)

    _write_jsonl(output_dir / "stage1_self_distill.jsonl", stage1_rows)
    _write_jsonl(output_dir / "stage2_offline_grpo_smoke.jsonl", grpo_smoke_rows)
    _write_jsonl(output_dir / "eval_heldout.jsonl", eval_rows)
    _write_jsonl(output_dir / "eval_smoke.jsonl", smoke_eval_rows)
    _write_jsonl(output_dir / "eval_anchors.jsonl", eval_anchors)
    _write_jsonl(output_dir / "eval_fresh.jsonl", fresh_rows)

    manifest = {
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "fresh_seed": fresh_seed,
        "reasoning_effort": reasoning_effort,
        "counts": {
            "stage1_self_distill": len(stage1_rows),
            "train_firewall_rows": len(train_cases),
            "train_firewall_pairs": len(train_cases) // 2,
            "train_capability_anchors": len(train_anchors),
            "anchor_fraction": round(len(train_anchors) / len(stage1_rows), 4),
            "stage2_offline_grpo_smoke": len(grpo_smoke_rows),
            "eval_heldout_rows": len(eval_rows),
            "eval_heldout_pairs": len(eval_rows) // 2,
            "eval_smoke_rows": len(smoke_eval_rows),
            "eval_smoke_pairs": len(smoke_eval_rows) // 2,
            "eval_anchors": len(eval_anchors),
            "eval_fresh_rows": len(fresh_rows),
            "eval_fresh_pairs": len(fresh_rows) // 2,
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NoPEGate deterministic datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("competition/nopegate/data"))
    parser.add_argument("--train-seed", type=int, default=20261206)
    parser.add_argument("--eval-seed", type=int, default=20261207)
    parser.add_argument("--fresh-seed", type=int, default=20261210)
    parser.add_argument("--reasoning-effort", type=str, default="low", choices=("low", "medium", "high"))
    args = parser.parse_args()

    manifest = build_all_datasets(
        args.output_dir,
        train_seed=args.train_seed,
        eval_seed=args.eval_seed,
        fresh_seed=args.fresh_seed,
        reasoning_effort=args.reasoning_effort,
    )
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
