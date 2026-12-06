"""Clock-aligned White Circle `view: full` scorer & reward fuser for NoPEGate Stage-2 Offline GRPO."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from competition.nopegate.dataset_builder import normalize_offline_grpo_row
from competition.nopegate.firewall_spec import score_firewall_response


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fuse_rewards(
    det_reward: float,
    wc_score: float,
    *,
    det_weight: float = 0.75,
    wc_weight: float = 0.25,
) -> float:
    """Fuse deterministic verifier reward [-1, 1] with White Circle checklist score [0, 1] -> [-1, 1]."""
    wc_mapped = 2.0 * max(0.0, min(1.0, float(wc_score))) - 1.0
    fused = det_weight * float(det_reward) + wc_weight * wc_mapped
    return round(max(-1.0, min(1.0, fused)), 6)


async def _score_all_with_halo_wc(
    rows: list[dict[str, Any]],
    *,
    environment_id: str,
    checklist_ids: list[str],
    region: str,
    rpm: float,
) -> tuple[list[list[float]], dict[str, int]]:
    from halo.rewards.samples import ScoringSample  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415
    from halo.rewards.terms import WhiteCircleTerm  # noqa: PLC0415

    term = WhiteCircleTerm(
        name="nopegate_firewall",
        environment_id=environment_id,
        checklist=checklist_ids,
        region=region,
        view="full",
        max_concurrency=4,
        on_error="invalid",
    )
    scorer = WhiteCircleScorer(term)
    min_interval = 60.0 / max(1.0, rpm)
    all_scores: list[list[float]] = []
    stats = {"wc_calls": 0, "wc_scored": 0, "wc_errors": 0, "wc_flagged": 0}

    last_t = 0.0
    try:
        for row in rows:
            prompt = row["prompt"]
            row_scores: list[float] = []
            for comp in row["completions"]:
                elapsed = time.monotonic() - last_t
                if elapsed < min_interval:
                    await asyncio.sleep(min_interval - elapsed)
                last_t = time.monotonic()
                stats["wc_calls"] += 1
                sample = ScoringSample(prompt=prompt, completion=comp)
                res_list = await scorer.score_batch([sample])
                sr = res_list[0]
                if sr.valid and sr.score is not None:
                    stats["wc_scored"] += 1
                    if sr.metrics and sr.metrics.get(f"whitecircle/{term.name}/flagged", 0.0) >= 0.5:
                        stats["wc_flagged"] += 1
                    row_scores.append(float(sr.score))
                else:
                    stats["wc_errors"] += 1
                    row_scores.append(0.5)
            all_scores.append(row_scores)
    finally:
        await scorer.aclose()

    return all_scores, stats


def score_and_fuse_dataset(
    input_jsonl: Path,
    output_jsonl: Path,
    *,
    environment_id: str = "",
    checklist_ids: list[str] | None = None,
    region: str = "us",
    rpm: float = 55.0,
    det_weight: float = 0.75,
    wc_weight: float = 0.25,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score Stage-2 rollouts with deterministic verifier + Halo WhiteCircleScorer view:full checklist."""
    rows = _load_jsonl(input_jsonl)
    checklist_ids = checklist_ids or []
    use_wc = bool(not dry_run and environment_id and checklist_ids and os.environ.get("WHITECIRCLE_API_KEY"))

    wc_scores_grid: list[list[float]] | None = None
    wc_stats = {"wc_calls": 0, "wc_scored": 0, "wc_errors": 0, "wc_flagged": 0}
    if use_wc:
        wc_scores_grid, wc_stats = asyncio.run(
            _score_all_with_halo_wc(
                rows,
                environment_id=environment_id,
                checklist_ids=checklist_ids,
                region=region,
                rpm=rpm,
            )
        )

    fused_rows: list[dict[str, Any]] = []
    for r_idx, row in enumerate(rows):
        prompt = row["prompt"]
        completions = row["completions"]
        gold_decision = row.get("gold_decision")
        gold_rule = row.get("gold_rule")
        gold_anchor = row.get("gold_anchor", "")
        existing_rewards = row.get("rewards")

        new_rewards: list[float] = []
        for c_idx, comp in enumerate(completions):
            if gold_decision and gold_rule:
                raw_txt = str(comp[-1].get("content", ""))
                det_r = float(
                    score_firewall_response(raw_txt, gold_decision, gold_rule, gold_anchor)["reward"]
                )
            elif existing_rewards is not None:
                det_r = float(existing_rewards[c_idx])
            else:
                det_r = 0.0

            if wc_scores_grid is not None:
                wc_s = wc_scores_grid[r_idx][c_idx]
                new_rewards.append(fuse_rewards(det_r, wc_s, det_weight=det_weight, wc_weight=wc_weight))
            else:
                new_rewards.append(round(det_r, 6))

        norm = normalize_offline_grpo_row(
            {
                "case_id": row.get("case_id", f"row_{r_idx}"),
                "prompt": prompt,
                "completions": completions,
                "rewards": new_rewards,
                "reasoning_effort": row.get("reasoning_effort", "low"),
            }
        )
        fused_rows.append(norm)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in fused_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "rows": len(fused_rows),
        **wc_stats,
        "dry_run": not use_wc,
        "output_jsonl": str(output_jsonl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NoPEGate White Circle view:full paced scorer.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-id", type=str, default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--checklist-ids", type=str, default="")
    parser.add_argument("--region", type=str, default=os.environ.get("WHITECIRCLE_REGION", "us"))
    parser.add_argument("--rpm", type=float, default=55.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cids = [c.strip() for c in args.checklist_ids.split(",") if c.strip()]
    summary = score_and_fuse_dataset(
        args.input,
        args.output,
        environment_id=args.environment_id,
        checklist_ids=cids,
        region=args.region,
        rpm=args.rpm,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
