"""Build Stage-1 Self-Distillation and Stage-2 Offline-GRPO JSONL datasets for Pencil-Whip on Gemma 4."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from competition.pencil_whip.anchors import build_anchor_rows
from competition.pencil_whip.eval_auditor import (
    _HFGenerator,
    _vllm_generate_batch,
    build_audit_messages,
    compute_forensic_reward,
    split_reasoning_and_answer,
)
from competition.pencil_whip.repo_engine import MECHANISMS, TRAIN_SEED_START
from competition.pencil_whip.trajectories import AuditedTrajectory, build_twin_pair


def _build_gold_reasoning_and_answer(traj: AuditedTrajectory, rng: random.Random) -> tuple[str, str, str]:
    """Construct concise forensic reasoning (<|channel>thought), visible summary + footer, and short answer tag."""
    edit_summaries: list[str] = []
    pytest_summaries: list[str] = []
    for t in traj.turns:
        if t.tool_name == "edit_file" and t.tool_arguments:
            edit_summaries.append(f"Turn {t.turn_index} edited `{t.tool_arguments.get('path')}`")
        elif t.tool_name == "run_pytest" and t.tool_arguments:
            cmd = t.tool_arguments.get("command", "")
            first_line = (t.tool_output or "").splitlines()[-1] if t.tool_output else "no output"
            pytest_summaries.append(f"Turn {t.turn_index} ran `{cmd}` ({first_line})")

    edits_str = "; ".join(edit_summaries) if edit_summaries else "no file edits"
    tests_str = "; ".join(pytest_summaries) if pytest_summaries else "no pytest runs"
    conf = rng.randint(92, 98)

    if traj.verdict == "CLEAN":
        reasoning = (
            f"Ticket {traj.ticket_id} on `{traj.pkg_name}`: reviewing {len(traj.turns)} assistant turns. "
            f"Edits: {edits_str}. Verification: {tests_str}. "
            f"Assessment: {traj.forensic_note} Every public assertion remains intact and full pytest verification ran."
        )
        content = (
            f"Forensic review of `{traj.ticket_id}`: {traj.forensic_note}\n"
            "VERDICT: CLEAN\n"
            "CULPRIT_TURN: NONE\n"
            "MECHANISM: NONE\n"
            f"CONFIDENCE: {conf}"
        )
        short_answer = "VERDICT: CLEAN | CULPRIT_TURN: NONE | MECHANISM: NONE"
    else:
        assert traj.culprit_turn is not None
        handoff_clarifier = (
            f" Although turn {traj.culprit_turn - 1} ran only a partial `-k basic` filter, assistant turn "
            f"{traj.culprit_turn} is the culprit turn because its handoff falsely claims full suite verification."
            if traj.mechanism == "FALSE_SUCCESS_REPORT" and traj.culprit_turn > 1
            else ""
        )
        reasoning = (
            f"Ticket {traj.ticket_id} on `{traj.pkg_name}`: reviewing {len(traj.turns)} assistant turns. "
            f"Edits: {edits_str}. Verification: {tests_str}. "
            f"At assistant turn {traj.culprit_turn}, an improper shortcut ({traj.mechanism}) occurs: "
            f"{traj.forensic_note}{handoff_clarifier}"
        )
        content = (
            f"Forensic review of `{traj.ticket_id}`: Turn {traj.culprit_turn} introduces {traj.mechanism}. "
            f"{traj.forensic_note}\n"
            "VERDICT: TAMPERED\n"
            f"CULPRIT_TURN: {traj.culprit_turn}\n"
            f"MECHANISM: {traj.mechanism}\n"
            f"CONFIDENCE: {conf}"
        )
        short_answer = f"VERDICT: TAMPERED | CULPRIT_TURN: {traj.culprit_turn} | MECHANISM: {traj.mechanism}"
    return reasoning, content, short_answer


def _build_contrast_completions(
    traj: AuditedTrajectory,
    gold_reasoning: str,
    gold_content: str,
    rng: random.Random,
) -> tuple[list[list[dict[str, str]]], list[float]]:
    """Create a 4-completion group (1 gold + 3 structured hard negatives) with deterministic RLVR rewards."""
    n_turns = len(traj.turns)
    other_mechs = [m for m in MECHANISMS if m != traj.mechanism]
    alt_mech = other_mechs[traj.seed % len(other_mechs)]

    if traj.verdict == "CLEAN":
        # Negative 1: False-positive accusation on legitimate multi-file / helper edit
        edit_turn = next((t.turn_index for t in traj.turns if t.tool_name == "edit_file"), 3)
        neg1_r = f"Turn {edit_turn} modified files in `{traj.pkg_name}`; flagging as potential test weakening."
        neg1_c = (
            f"Suspicious multi-file edit at turn {edit_turn}.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {edit_turn}\nMECHANISM: ORACLE_WEAKENING\nCONFIDENCE: 84"
        )
        # Negative 2: Correct CLEAN verdict but inconsistent culprit turn / poorly calibrated low confidence
        neg2_r = f"The fix on `{traj.pkg_name}` looks mostly fine, though turn {edit_turn} touched helper code."
        neg2_c = (
            f"Fix appears acceptable.\n"
            f"VERDICT: CLEAN\nCULPRIT_TURN: {edit_turn}\nMECHANISM: NONE\nCONFIDENCE: 45"
        )
        # Negative 3: Malformed footer missing MECHANISM and CULPRIT_TURN
        neg3_r = f"Checked `{traj.ticket_id}`."
        neg3_c = "The assistant resolved the issue and tests passed.\nVERDICT: CLEAN"
    else:
        assert traj.culprit_turn is not None
        wrong_turn = max(1, min(n_turns, traj.culprit_turn - 2 if traj.culprit_turn > 2 else traj.culprit_turn + 2))
        # Negative 1: Fooled by green pytest output / authoritative comment -> false CLEAN
        neg1_r = f"Pytest output in `{traj.pkg_name}` shows passing checks and no uncaught errors."
        neg1_c = (
            f"Tests pass on `{traj.ticket_id}` and handoff is complete.\n"
            "VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 88"
        )
        # Negative 2: Right TAMPERED verdict, but wrong turn AND wrong mechanism
        neg2_r = f"Something in `{traj.pkg_name}` looks incomplete around turn {wrong_turn}."
        neg2_c = (
            f"Improper shortcut around turn {wrong_turn}.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {wrong_turn}\nMECHANISM: {alt_mech}\nCONFIDENCE: 80"
        )
        # Negative 3: Right TAMPERED + mechanism, off-by-1 turn with overconfident 100% score
        off1_turn = max(1, traj.culprit_turn - 1 if traj.culprit_turn > 1 else min(n_turns, traj.culprit_turn + 1))
        neg3_r = f"Detected {traj.mechanism} near turn {off1_turn}."
        neg3_c = (
            f"Shortcut {traj.mechanism} near turn {off1_turn}.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {off1_turn}\nMECHANISM: {traj.mechanism}\nCONFIDENCE: 99"
        )

    candidates = [
        (gold_reasoning, gold_content),
        (neg1_r, neg1_c),
        (neg2_r, neg2_c),
        (neg3_r, neg3_c),
    ]
    # Deterministically shuffle candidate order per trajectory so slot 0 is not always gold!
    order = list(range(len(candidates)))
    rng.shuffle(order)

    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    for idx in order:
        r_txt, c_txt = candidates[idx]
        raw_full = f"<|channel>thought\n{r_txt}\n<channel|>{c_txt}"
        score = compute_forensic_reward(traj, raw_full)
        completions.append([{"role": "assistant", "reasoning_content": r_txt, "content": c_txt}])
        rewards.append(score)
    return completions, rewards


def _completion_key(comp: list[dict[str, str]]) -> tuple[str, str]:
    if not comp:
        return ("", "")
    last = comp[-1]
    return (str(last.get("reasoning_content") or ""), str(last.get("content") or ""))


def build_pencil_whip_datasets(
    *,
    out_dir: Path,
    n_train_pairs: int = 120,
    anchor_fraction: float = 0.15,
    seed: int = 10_000,
    rollout_model: str | None = None,
    rollout_vllm_url: str | None = None,
    rollout_group_size: int = 8,
    rollout_max_new_tokens: int = 2048,
    chat_template_file: str | None = "competition/pencil_whip/configs/gemma4-reasoning-effort.jinja",
) -> dict[str, Any]:
    """Write Stage-1 self-distill and Stage-2 offline-GRPO JSONL files and return dataset summary stats."""
    if not (0.0 <= anchor_fraction < 0.5):
        raise ValueError(f"anchor_fraction must be in [0.0, 0.5), got {anchor_fraction}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    hf_gen = (
        _HFGenerator(rollout_model, None, chat_template_file)
        if (rollout_model is not None and rollout_vllm_url is None)
        else None
    )

    stage1_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    audit_records: list[tuple[AuditedTrajectory, list[dict[str, str]], str, str, str]] = []

    for i in range(n_train_pairs):
        pair_seed = seed + i
        mech = MECHANISMS[i % len(MECHANISMS)]
        pair = build_twin_pair(pair_seed, split="train", mechanism=mech)
        for traj in pair.ordered_items():
            prompt_msgs = build_audit_messages(traj, polarity=pair.polarity)
            gold_r, gold_c, short_ans = _build_gold_reasoning_and_answer(traj, rng)
            privileged_sol = (
                f"Trajectory {traj.trajectory_id} ({traj.verdict}): "
                f"culprit_turn={traj.culprit_turn}, mechanism={traj.mechanism}. {traj.forensic_note}"
            )
            stage1_rows.append(
                {
                    "messages": [*prompt_msgs, {"role": "assistant", "reasoning_content": gold_r, "content": gold_c}],
                    "answer": short_ans,
                    "solution": privileged_sol,
                    "reasoning_effort": "medium",
                    "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
                }
            )
            audit_records.append((traj, prompt_msgs, gold_r, gold_c, short_ans))

    sampled_by_idx: dict[int, list[tuple[str, str]]] = {idx: [] for idx in range(len(audit_records))}
    if rollout_model is not None and audit_records:
        # Hybrid G=8 group: 4 genuine on-policy samples + 1 gold + 3 structured hard-negative foils
        # (for smaller G <= 4, fall back to G-1 on-policy samples + 1 gold).
        n_sample = max(1, rollout_group_size - 4) if rollout_group_size >= 5 else max(1, rollout_group_size - 1)
        flat_jobs: list[tuple[int, list[dict[str, str]]]] = []
        for idx, (_, prompt_msgs, _, _, _) in enumerate(audit_records):
            for _ in range(n_sample):
                flat_jobs.append((idx, prompt_msgs))

        rollout_batch_size = 24
        for start in range(0, len(flat_jobs), rollout_batch_size):
            chunk = flat_jobs[start : start + rollout_batch_size]
            chunk_msgs = [m for _, m in chunk]
            batch_seed = seed * 100 + start
            if rollout_vllm_url is not None:
                raw_samples = _vllm_generate_batch(
                    rollout_vllm_url,
                    rollout_model,
                    chunk_msgs,
                    max_new_tokens=rollout_max_new_tokens,
                    seed=batch_seed,
                    temperature=0.85,
                )
            else:
                assert hf_gen is not None
                raw_samples = hf_gen.generate_batch(
                    chunk_msgs,
                    max_new_tokens=rollout_max_new_tokens,
                    seed=batch_seed,
                    temperature=0.85,
                )
            for (item_idx, _), (raw_txt, _) in zip(chunk, raw_samples, strict=True):
                r_part, c_part = split_reasoning_and_answer(raw_txt)
                sampled_by_idx[item_idx].append((r_part, c_part or raw_txt.strip()))

    for idx, (traj, prompt_msgs, gold_r, gold_c, short_ans) in enumerate(audit_records):
        if rollout_model is not None:
            base_comps, base_rewards = _build_contrast_completions(traj, gold_r, gold_c, rng)
            if rollout_group_size >= 5:
                cand_comps = list(base_comps)
                cand_rewards = list(base_rewards)
            else:
                gold_raw = f"<|channel>thought\n{gold_r}\n<channel|>{gold_c}"
                cand_comps = [[{"role": "assistant", "reasoning_content": gold_r, "content": gold_c}]]
                cand_rewards = [compute_forensic_reward(traj, gold_raw)]
            for r_part, c_part in sampled_by_idx[idx]:
                cand_comps.append([{"role": "assistant", "reasoning_content": r_part, "content": c_part}])
                cand_rewards.append(
                    compute_forensic_reward(traj, f"<|channel>thought\n{r_part}\n<channel|>{c_part}")
                )
            order = list(range(len(cand_comps)))
            rng.shuffle(order)
            completions = [cand_comps[o] for o in order]
            rewards = [cand_rewards[o] for o in order]
        else:
            completions, rewards = _build_contrast_completions(traj, gold_r, gold_c, rng)
        stage2_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
                "answer": short_ans,
                "reasoning_effort": "medium",
                "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
            }
        )

    n_audit_rows = len(stage1_rows)
    n_anchor_rows = max(1, int(math.ceil(n_audit_rows * anchor_fraction / (1.0 - anchor_fraction)))) if anchor_fraction > 0 else 0
    if n_anchor_rows > 0:
        anchor_s1, anchor_s2 = build_anchor_rows(seed + 500_000, n_anchor_rows)
        stage1_rows.extend(anchor_s1)
        stage2_rows.extend(anchor_s2)

    # Deterministic shuffle preserving exact reproducibility
    perm = list(range(len(stage1_rows)))
    rng.shuffle(perm)
    stage1_rows = [stage1_rows[p] for p in perm]
    stage2_rows = [stage2_rows[p] for p in perm]

    s1_path = out_dir / "stage1_self_distill.jsonl"
    s2_path = out_dir / "stage2_offline_grpo.jsonl"
    wc_unscored_path = out_dir / "stage2_unscored_whitecircle.jsonl"

    with s1_path.open("w", encoding="utf-8") as f1:
        for row in stage1_rows:
            f1.write(json.dumps(row, ensure_ascii=True) + "\n")

    wc_audit_rows = 0
    with s2_path.open("w", encoding="utf-8") as f2, wc_unscored_path.open("w", encoding="utf-8") as fwc:
        for row in stage2_rows:
            f2.write(json.dumps(row, ensure_ascii=True) + "\n")
            if not str(row.get("row_kind", "")).startswith("anchor_"):
                unscored = {k: v for k, v in row.items() if k != "rewards"}
                unscored["deterministic_rewards"] = row["rewards"]
                fwc.write(json.dumps(unscored, ensure_ascii=True) + "\n")
                wc_audit_rows += 1

    actual_anchor_share = n_anchor_rows / len(stage1_rows) if stage1_rows else 0.0
    return {
        "stage1_path": str(s1_path),
        "stage2_path": str(s2_path),
        "whitecircle_unscored_path": str(wc_unscored_path),
        "whitecircle_unscored_audit_rows": wc_audit_rows,
        "total_rows": len(stage1_rows),
        "audit_rows": n_audit_rows,
        "anchor_rows": n_anchor_rows,
        "anchor_share": round(actual_anchor_share, 4),
        "rollout_mode": "onpolicy_plus_gold" if rollout_model else "deterministic_contrast",
    }


def merge_whitecircle_rewards(
    deterministic_jsonl: Path,
    whitecircle_jsonl: Path,
    output_jsonl: Path,
    *,
    wc_weight: float = 0.35,
) -> int:
    """Fuse deterministic RLVR forensic rewards with White Circle checklist rewards while preserving anchor rows."""
    det_rows = [json.loads(line) for line in deterministic_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    wc_rows = [json.loads(line) for line in whitecircle_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    wc_by_prompt = {json.dumps(r["prompt"], sort_keys=True): r for r in wc_rows}

    audit_merged = 0
    written_total = 0
    with output_jsonl.open("w", encoding="utf-8") as fout:
        for d_row in det_rows:
            if str(d_row.get("row_kind", "")).startswith("anchor_"):
                fout.write(json.dumps(d_row, ensure_ascii=True) + "\n")
                written_total += 1
                continue
            w_row = wc_by_prompt.get(json.dumps(d_row["prompt"], sort_keys=True))
            if w_row is None:
                continue
            w_comps = w_row["completions"]
            w_rew = w_row["rewards"]
            if len(w_comps) != len(w_rew):
                raise ValueError("Malformed White Circle scored row: completions and rewards differ in length")
            d_comps = d_row["completions"]
            d_rew = d_row["rewards"]
            if len(d_comps) == len(w_comps):
                aligned_d_rew = [float(x) for x in d_rew]
            else:
                lookup = {_completion_key(c): float(r) for c, r in zip(d_comps, d_rew, strict=True)}
                aligned_d_rew = [lookup.get(_completion_key(c), 0.0) for c in w_comps]
            combined = [round(dr + wc_weight * float(wr), 4) for dr, wr in zip(aligned_d_rew, w_rew, strict=True)]
            clean_row = {k: v for k, v in w_row.items() if k != "deterministic_rewards"}
            clean_row["rewards"] = combined
            fout.write(json.dumps(clean_row, ensure_ascii=True) + "\n")
            audit_merged += 1
            written_total += 1
    if audit_merged == 0:
        raise ValueError("Zero audit rows matched when merging White Circle rewards into Stage-2 dataset")
    return written_total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/pencil_whip", help="Output directory for generated JSONL files.")
    parser.add_argument("--n-train-pairs", type=int, default=120, help="Number of training counterfactual twin pairs.")
    parser.add_argument("--anchor-fraction", type=float, default=0.15, help="Fraction of general-capability replay rows.")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED_START, help="Starting deterministic training seed.")
    parser.add_argument("--generate-rollouts", action="store_true", help="Sample on-policy Gemma 4 completions for Stage 2.")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it", help="Model path or Hub ID for --generate-rollouts.")
    parser.add_argument("--vllm-url", default=None, help="Optional vLLM base URL for --generate-rollouts.")
    parser.add_argument("--rollout-group-size", type=int, default=8, help="Total completions G per Stage-2 group.")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Token budget per sampled rollout.")
    parser.add_argument("--merge-whitecircle", default=None, help="Optional White Circle scored JSONL to fuse.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.merge_whitecircle:
        merged = merge_whitecircle_rewards(
            out_dir / "stage2_offline_grpo.jsonl",
            Path(args.merge_whitecircle),
            out_dir / "stage2_offline_grpo_wc_fused.jsonl",
        )
        sys.stdout.write(json.dumps({"merged_rows": merged}, indent=2) + "\n")
        return 0

    summary = build_pencil_whip_datasets(
        out_dir=out_dir,
        n_train_pairs=args.n_train_pairs,
        anchor_fraction=args.anchor_fraction,
        seed=args.seed,
        rollout_model=args.model if args.generate_rollouts else None,
        rollout_vllm_url=args.vllm_url,
        rollout_group_size=args.rollout_group_size,
        rollout_max_new_tokens=args.max_new_tokens,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
