"""Clock-aligned White Circle `view: full` scorer & reward fuser for NoPEGate Stage-2 Offline GRPO."""

from __future__ import annotations

import argparse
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


def _score_completion_whitecircle(
    client: Any,
    *,
    environment_id: str,
    checklist_ids: list[str],
    prompt_messages: list[dict[str, Any]],
    completion_messages: list[dict[str, Any]],
    session_id: str,
) -> dict[str, Any]:
    """Send one prompt+completion conversation to White Circle `view: full` and return checklist score."""
    events: list[dict[str, Any]] = []
    for m in prompt_messages:
        events.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
    for m in completion_messages:
        content = str(m.get("content", ""))
        if m.get("reasoning_content"):
            content = f"[reasoning]\n{m['reasoning_content']}\n[/reasoning]\n{content}"
        events.append({"role": m.get("role", "assistant"), "content": content})

    if not events or not events[-1]["content"].strip():
        return {"score": 0.0, "flagged": True, "error": "empty_completion"}

    resp = client.events.create(
        environment_id=environment_id,
        external_session_id=session_id,
        events=events,
    )
    verdicts = getattr(resp, "verdicts", None) or (resp.get("verdicts") if isinstance(resp, dict) else [])
    flagged_items = 0
    checked_items = 0
    wanted = set(checklist_ids)
    for v in verdicts or []:
        pid = v.get("policy_id") if isinstance(v, dict) else getattr(v, "policy_id", None)
        if wanted and pid not in wanted:
            continue
        checked_items += 1
        if v.get("flagged") if isinstance(v, dict) else getattr(v, "flagged", False):
            flagged_items += 1

    if checked_items == 0:
        return {"score": 0.5, "flagged": False, "error": "no_matching_verdict"}
    confidence = flagged_items / checked_items
    return {"score": round(1.0 - confidence, 6), "flagged": confidence >= 0.5, "error": None}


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


def score_and_fuse_dataset(
    input_jsonl: Path,
    output_jsonl: Path,
    *,
    environment_id: str = "",
    checklist_ids: list[str] | None = None,
    region: str = "us",
    rpm: float = 50.0,
    det_weight: float = 0.75,
    wc_weight: float = 0.25,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Score Stage-2 rollouts with deterministic verifier + optional clock-aligned White Circle checklist."""
    rows = _load_jsonl(input_jsonl)
    checklist_ids = checklist_ids or []
    min_interval = 60.0 / max(1.0, rpm)

    client = None
    if not dry_run and environment_id and os.environ.get("WHITECIRCLE_API_KEY"):
        from whitecircle import WhiteCircle  # noqa: PLC0415  # type: ignore[import-not-found]

        base_url = f"https://{region}.whitecircle.com"
        client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], base_url=base_url)

    fused_rows: list[dict[str, Any]] = []
    wc_calls = 0
    wc_errors = 0
    last_call_t = 0.0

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

            if client is not None:
                elapsed = time.monotonic() - last_call_t
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                last_call_t = time.monotonic()
                wc_calls += 1
                try:
                    wc_res = _score_completion_whitecircle(
                        client,
                        environment_id=environment_id,
                        checklist_ids=checklist_ids,
                        prompt_messages=prompt,
                        completion_messages=comp,
                        session_id=f"nopegate-{r_idx}-{c_idx}-{int(time.time())}",
                    )
                    if wc_res["error"]:
                        wc_errors += 1
                    wc_s = float(wc_res["score"])
                except Exception:
                    wc_errors += 1
                    wc_s = 0.5
                new_rewards.append(fuse_rewards(det_r, wc_s, det_weight=det_weight, wc_weight=wc_weight))
            else:
                # Dry-run or offline deterministic mode: preserve pure deterministic reward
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
        "wc_calls": wc_calls,
        "wc_errors": wc_errors,
        "dry_run": dry_run or client is None,
        "output_jsonl": str(output_jsonl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NoPEGate White Circle view:full paced scorer.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-id", type=str, default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--checklist-ids", type=str, default="")
    parser.add_argument("--region", type=str, default=os.environ.get("WHITECIRCLE_REGION", "us"))
    parser.add_argument("--rpm", type=float, default=50.0)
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
