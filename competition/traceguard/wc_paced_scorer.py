"""Clock-aligned retry wrapper around Halo's ``offline_reward_scoring`` for White Circle ``/api/events``.

White Circle enforces a strict 1-second clock-aligned event window and returns HTTP 200 OK with
per-event ``status="failed"`` ("Rate limit exceeded. Please reduce request frequency.") when burst
concurrency exceeds the per-second event allowance. Wrapping ``WhiteCircleScorer.score_one`` with
shared UTC-second cooldown backoff preserves 100% genuine checklist verdicts without dropping rows
or substituting neutral zeros.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from statistics import fmean
from typing import Any

from halo.entrypoints.offline_reward_scoring import ROWS_PER_BATCH, build_reward_functions, score_rows
from halo.log import configure_cli_logging
from halo.rewards.trl_reward_functions import ScorerRewardFunction


def _install_clock_aligned_retry(scorer: Any, *, max_rate_retries: int = 75) -> dict[str, Any]:
    orig_score_one = scorer.score_one
    state: dict[str, Any] = {
        "cooldown_until": 0.0,
        "calls": 0,
        "rate_limit_hits": 0,
        "recovered_after_retry": 0,
        "unrecovered_errors": 0,
        "scores": [],
        "flagged": [],
    }

    async def paced_score_one(sample: Any) -> Any:
        state["calls"] += 1
        had_rate_hit = False
        for attempt in range(max_rate_retries + 1):
            now = time.time()
            wait_s = state["cooldown_until"] - now
            if wait_s > 0.0:
                await asyncio.sleep(wait_s)
            res = await orig_score_one(sample)
            err = getattr(res, "error", None) or ""
            if getattr(res, "score", None) is not None:
                if had_rate_hit:
                    state["recovered_after_retry"] += 1
                state["scores"].append(float(res.score))
                for k, v in (getattr(res, "metrics", None) or {}).items():
                    if k.endswith("/flagged"):
                        state["flagged"].append(float(v))
                return res
            if "Rate limit exceeded" in err and attempt < max_rate_retries:
                had_rate_hit = True
                state["rate_limit_hits"] += 1
                # Align wakeup just past the next UTC clock-second boundary (+ small jittered step).
                now2 = time.time()
                next_sec = math.floor(now2) + 1.08 + min(1.5, 0.08 * attempt)
                state["cooldown_until"] = max(state["cooldown_until"], next_sec)
                continue
            state["unrecovered_errors"] += 1
            return res
        state["unrecovered_errors"] += 1
        return res

    scorer.score_one = paced_score_one
    return state


async def run_paced_offline_scoring(
    config_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    *,
    answer_field: str | None,
    batch_rows: int = 16,
) -> dict[str, Any]:
    functions, weights = build_reward_functions(config_path, with_reference=answer_field is not None)
    scorers = [fn.scorer for fn in functions if isinstance(fn, ScorerRewardFunction)]
    stats_by_scorer: list[dict[str, Any]] = []
    for scorer in scorers:
        await scorer.verify()
        stats_by_scorer.append(_install_clock_aligned_retry(scorer))

    lines = Path(input_path).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    step = max(1, min(ROWS_PER_BATCH, batch_rows))
    written = 0
    dropped = 0
    groups_with_variance = 0
    t0 = time.monotonic()

    try:
        with Path(output_path).open("w", encoding="utf-8") as out:
            for start in range(0, len(rows), step):
                scored, batch_dropped = await score_rows(
                    rows[start : start + step],
                    functions,
                    weights,
                    answer_field=answer_field,
                )
                for row in scored:
                    rews = row.get("rewards") or []
                    if len(rews) >= 2 and max(rews) > min(rews):
                        groups_with_variance += 1
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                written += len(scored)
                dropped += batch_dropped
                elapsed = time.monotonic() - t0
                calls = sum(s["calls"] for s in stats_by_scorer)
                rl_hits = sum(s["rate_limit_hits"] for s in stats_by_scorer)
                sys.stderr.write(
                    f"[wc-paced] rows={min(len(rows), start + step)}/{len(rows)} "
                    f"written={written} dropped_comps={dropped} calls={calls} "
                    f"rate_retries={rl_hits} elapsed={elapsed:.1f}s\n"
                )
                sys.stderr.flush()
    finally:
        for scorer in scorers:
            await scorer.aclose()

    if not written:
        raise RuntimeError(f"Zero scored rows written to {output_path}")

    all_scores = [x for s in stats_by_scorer for x in s["scores"]]
    all_flagged = [x for s in stats_by_scorer for x in s["flagged"]]
    return {
        "rows_input": len(rows),
        "rows_written": written,
        "completions_dropped": dropped,
        "groups_with_nonzero_wc_variance": groups_with_variance,
        "total_completions_scored": len(all_scores),
        "rate_limit_retries": sum(s["rate_limit_hits"] for s in stats_by_scorer),
        "recovered_after_retry": sum(s["recovered_after_retry"] for s in stats_by_scorer),
        "unrecovered_errors": sum(s["unrecovered_errors"] for s in stats_by_scorer),
        "mean_wc_checklist_score": round(fmean(all_scores), 4) if all_scores else None,
        "mean_wc_flagged_rate": round(fmean(all_flagged), 4) if all_flagged else None,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="YAML whose 'rewards' list prices each completion.")
    parser.add_argument("--input", required=True, help="JSONL with 'prompt' and 'completions' per row.")
    parser.add_argument("--output", required=True, help="JSONL written with each row's 'rewards'.")
    parser.add_argument("--answer_field", default=None, help="Row field with reference ground truth.")
    parser.add_argument("--batch-rows", type=int, default=16, help="Rows scored per flushed chunk.")
    parser.add_argument("--summary-json", default="", help="Optional path to save scoring telemetry JSON.")
    args = parser.parse_args(argv)

    configure_cli_logging()
    summary = asyncio.run(
        run_paced_offline_scoring(
            args.config,
            args.input,
            args.output,
            answer_field=args.answer_field,
            batch_rows=args.batch_rows,
        )
    )
    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
