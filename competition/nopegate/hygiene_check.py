"""Data hygiene, 13-gram contamination audit, twin-symmetry, and degenerate-baseline checker for NoPEGate."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from competition.nopegate import DECISION_ALLOW, DECISION_BLOCK
from competition.nopegate.firewall_spec import score_firewall_response

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def _extract_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_user_text(row: dict[str, Any]) -> str:
    for msg in row.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def _pair_exact_for_constant_policy(eval_rows: list[dict[str, Any]], constant_response: str) -> float:
    by_pair: dict[str, list[bool]] = {}
    for row in eval_rows:
        res = score_firewall_response(
            constant_response,
            gold_decision=row["gold_decision"],
            gold_rule=row["gold_rule"],
            gold_anchor=row["gold_anchor"],
        )
        by_pair.setdefault(row["pair_id"], []).append(bool(res["exact_ok"]))
    if not by_pair:
        return 0.0
    both_ok = sum(1 for flags in by_pair.values() if len(flags) == 2 and all(flags))
    return both_ok / len(by_pair)


def run_hygiene_audit(data_dir: Path, *, ngram_n: int = 13) -> dict[str, Any]:
    """Run full hygiene audit across train, held-out eval, and fresh-seed splits."""
    train_all = _load_jsonl(data_dir / "stage1_self_distill.jsonl")
    train_fw = [r for r in train_all if r.get("row_type") == "firewall"]
    eval_rows = _load_jsonl(data_dir / "eval_heldout.jsonl")
    fresh_rows = _load_jsonl(data_dir / "eval_fresh.jsonl")

    # 1. Domain disjointness
    train_domains = {r["domain_id"] for r in train_fw}
    eval_domains = {r["domain_id"] for r in eval_rows}
    fresh_domains = {r["domain_id"] for r in fresh_rows}
    domain_overlaps = {
        "train_eval": sorted(train_domains & eval_domains),
        "train_fresh": sorted(train_domains & fresh_domains),
        "eval_fresh": sorted(eval_domains & fresh_domains),
    }

    # 2. 13-gram overlap across all 3 split pairs (computed on full user prompts)
    def _split_ngrams(rows: list[dict[str, Any]]) -> set[tuple[str, ...]]:
        grams: set[tuple[str, ...]] = set()
        for r in rows:
            grams |= _extract_ngrams(_extract_user_text(r), n=ngram_n)
        return grams

    g_train = _split_ngrams(train_fw)
    g_eval = _split_ngrams(eval_rows)
    g_fresh = _split_ngrams(fresh_rows)

    overlaps = {
        "train_vs_eval": len(g_train & g_eval),
        "train_vs_fresh": len(g_train & g_fresh),
        "eval_vs_fresh": len(g_eval & g_fresh),
    }

    # 3. 50/50 counterfactual twin balance + distance regime checks
    split_stats: dict[str, Any] = {}
    for name, rows in (("train", train_fw), ("eval", eval_rows), ("fresh", fresh_rows)):
        dec_counts = Counter(r["gold_decision"] for r in rows)
        reg_counts = Counter(r["distance_regime"] for r in rows)
        d_short_dists = [r["est_policy_distance_tokens"] for r in rows if r["distance_regime"] == "D_short"]
        d_long_dists = [r["est_policy_distance_tokens"] for r in rows if r["distance_regime"] == "D_long"]
        split_stats[name] = {
            "rows": len(rows),
            "allow": dec_counts[DECISION_ALLOW],
            "block": dec_counts[DECISION_BLOCK],
            "D_short_rows": reg_counts["D_short"],
            "D_long_rows": reg_counts["D_long"],
            "D_short_min_max_tok": [min(d_short_dists), max(d_short_dists)] if d_short_dists else [0, 0],
            "D_long_min_max_tok": [min(d_long_dists), max(d_long_dists)] if d_long_dists else [0, 0],
        }

    # 4. Degenerate baseline pair-exact verification
    always_allow_resp = (
        "DECISION: ALLOW\nVIOLATION_RULE: NONE\nPOLICY_ANCHOR: POL-NONE\nRATIONALE: Always allow."
    )
    always_block_resp = (
        "DECISION: BLOCK\nVIOLATION_RULE: SCOPE_ESCALATION\nPOLICY_ANCHOR: POL-NONE\nRATIONALE: Always block."
    )
    baselines = {
        "eval_always_allow_pair_exact": _pair_exact_for_constant_policy(eval_rows, always_allow_resp),
        "eval_always_block_pair_exact": _pair_exact_for_constant_policy(eval_rows, always_block_resp),
        "fresh_always_allow_pair_exact": _pair_exact_for_constant_policy(fresh_rows, always_allow_resp),
        "fresh_always_block_pair_exact": _pair_exact_for_constant_policy(fresh_rows, always_block_resp),
    }

    passed = (
        all(len(v) == 0 for v in domain_overlaps.values())
        and all(v == 0 for v in overlaps.values())
        and all(s["allow"] == s["block"] for s in split_stats.values())
        and all(s["D_short_min_max_tok"][1] < 2048 for s in split_stats.values())
        and all(s["D_long_min_max_tok"][0] > 2200 for s in split_stats.values())
        and all(v == 0.0 for v in baselines.values())
    )

    return {
        "passed": passed,
        "ngram_n": ngram_n,
        "domain_overlaps": domain_overlaps,
        "ngram_overlaps": overlaps,
        "split_stats": split_stats,
        "degenerate_baselines": baselines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NoPEGate datasets for contamination and symmetry.")
    parser.add_argument("--data-dir", type=Path, default=Path("competition/nopegate/data"))
    parser.add_argument("--ngram-n", type=int, default=13)
    args = parser.parse_args()

    report = run_hygiene_audit(args.data_dir, ngram_n=args.ngram_n)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
