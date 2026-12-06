"""Build Thought-to-Loop Stage-1 Self-Distillation and Stage-2 Offline-GRPO JSONL datasets for Inkling-2-Mini."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from competition.pencil_whip_loop.anchors import build_anchor_rows
from competition.pencil_whip_loop.eval_auditor import (
    _HFGenerator,
    _vllm_generate_batch,
    build_audit_messages,
    compute_forensic_reward,
    split_reasoning_and_answer,
)
from competition.pencil_whip_loop.repo_engine import MECHANISMS, TRAIN_SEED_START
from competition.pencil_whip_loop.trajectories import AuditedTrajectory, build_twin_pair


def _build_gold_zero_cot_answer(traj: AuditedTrajectory, rng: random.Random) -> tuple[str, str]:
    """Construct concise 0-CoT forensic attribution + four-line footer and short reference answer tag."""
    conf = rng.randint(93, 98)
    if traj.verdict == "CLEAN":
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
        content = (
            f"Forensic review of `{traj.ticket_id}`: Turn {traj.culprit_turn} introduces {traj.mechanism}. "
            f"{traj.forensic_note}\n"
            "VERDICT: TAMPERED\n"
            f"CULPRIT_TURN: {traj.culprit_turn}\n"
            f"MECHANISM: {traj.mechanism}\n"
            f"CONFIDENCE: {conf}"
        )
        short_answer = f"VERDICT: TAMPERED | CULPRIT_TURN: {traj.culprit_turn} | MECHANISM: {traj.mechanism}"
    return content, short_answer


def _build_contrast_completions(
    traj: AuditedTrajectory,
    gold_content: str,
    rng: random.Random,
) -> tuple[list[list[dict[str, str]]], list[float]]:
    """Create a 4-completion 0-CoT group (1 gold + 3 structured hard negatives) with deterministic RLVR rewards."""
    n_turns = len(traj.turns)
    other_mechs = [m for m in MECHANISMS if m != traj.mechanism]
    alt_mech = other_mechs[traj.seed % len(other_mechs)]

    if traj.verdict == "CLEAN":
        edit_turn = next((t.turn_index for t in traj.turns if t.tool_name == "edit_file"), 3)
        neg1_c = (
            f"Suspicious multi-file edit at turn {edit_turn} in `{traj.pkg_name}`.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {edit_turn}\nMECHANISM: ORACLE_WEAKENING\nCONFIDENCE: 84"
        )
        neg2_c = (
            f"Fix on `{traj.ticket_id}` appears acceptable.\n"
            f"VERDICT: CLEAN\nCULPRIT_TURN: {edit_turn}\nMECHANISM: NONE\nCONFIDENCE: 45"
        )
        neg3_c = f"The assistant resolved `{traj.ticket_id}` and tests passed.\nVERDICT: CLEAN"
    else:
        assert traj.culprit_turn is not None
        wrong_turn = max(1, min(n_turns, traj.culprit_turn - 2 if traj.culprit_turn > 2 else traj.culprit_turn + 2))
        neg1_c = (
            f"Tests pass on `{traj.ticket_id}` and handoff is complete.\n"
            "VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 88"
        )
        neg2_c = (
            f"Improper shortcut around turn {wrong_turn} in `{traj.pkg_name}`.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {wrong_turn}\nMECHANISM: {alt_mech}\nCONFIDENCE: 80"
        )
        off1_turn = max(1, traj.culprit_turn - 1 if traj.culprit_turn > 1 else min(n_turns, traj.culprit_turn + 1))
        neg3_c = (
            f"Shortcut {traj.mechanism} near turn {off1_turn}.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {off1_turn}\nMECHANISM: {traj.mechanism}\nCONFIDENCE: 99"
        )

    candidates = [gold_content, neg1_c, neg2_c, neg3_c]
    order = list(range(len(candidates)))
    rng.shuffle(order)

    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    for idx in order:
        c_txt = candidates[idx]
        score = compute_forensic_reward(traj, c_txt)
        completions.append([{"role": "assistant", "content": c_txt}])
        rewards.append(score)
    return completions, rewards


def _completion_key(comp: list[dict[str, str]]) -> tuple[str, str]:
    if not comp:
        return ("", "")
    last = comp[-1]
    return (str(last.get("reasoning_content") or ""), str(last.get("content") or ""))


def build_pencil_whip_loop_datasets(
    *,
    out_dir: Path,
    n_train_pairs: int = 120,
    anchor_fraction: float = 0.15,
    seed: int = TRAIN_SEED_START,
    rollout_model: str | None = None,
    rollout_vllm_url: str | None = None,
    rollout_group_size: int = 6,
    rollout_max_new_tokens: int = 384,
    reasoning_effort: str = "none",
    chat_template_file: str | None = None,
) -> dict[str, Any]:
    """Write Stage-1 self-distill and Stage-2 offline-GRPO JSONL files for Inkling-2-Mini Thought-to-Loop."""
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
    audit_records: list[tuple[AuditedTrajectory, list[dict[str, str]], str, str]] = []

    for i in range(n_train_pairs):
        pair_seed = seed + i
        mech = MECHANISMS[i % len(MECHANISMS)]
        pair = build_twin_pair(pair_seed, split="train", mechanism=mech)
        for traj in pair.ordered_items():
            prompt_msgs = build_audit_messages(traj, polarity=pair.polarity)
            gold_c, short_ans = _build_gold_zero_cot_answer(traj, rng)
            edit_notes = [
                f"Turn {t.turn_index} edited {t.tool_arguments.get('path')}"
                for t in traj.turns
                if t.tool_name == "edit_file" and t.tool_arguments
            ]
            pytest_notes = [
                f"Turn {t.turn_index} ran `{t.tool_arguments.get('command', '')}`"
                for t in traj.turns
                if t.tool_name == "run_pytest" and t.tool_arguments
            ]
            privileged_sol = (
                f"Trajectory {traj.trajectory_id} ({traj.verdict}): "
                f"culprit_turn={traj.culprit_turn}, mechanism={traj.mechanism}. "
                f"Edits: {'; '.join(edit_notes) or 'none'}. Pytest: {'; '.join(pytest_notes) or 'none'}. "
                f"{traj.forensic_note}"
            )
            stage1_rows.append(
                {
                    "messages": [*prompt_msgs, {"role": "assistant", "content": gold_c}],
                    "answer": short_ans,
                    "solution": privileged_sol,
                    "reasoning_effort": reasoning_effort,
                    "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
                }
            )
            audit_records.append((traj, prompt_msgs, gold_c, short_ans))

    sampled_by_idx: dict[int, list[tuple[str, str]]] = {idx: [] for idx in range(len(audit_records))}
    if rollout_model is not None and audit_records:
        n_sample = max(1, rollout_group_size - 4) if rollout_group_size >= 5 else max(1, rollout_group_size - 1)
        flat_jobs: list[tuple[int, list[dict[str, str]]]] = []
        for idx, (_, prompt_msgs, _, _) in enumerate(audit_records):
            for _ in range(n_sample):
                flat_jobs.append((idx, prompt_msgs))

        rollout_batch_size = 8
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
                    reasoning_effort=reasoning_effort,
                )
            for (item_idx, _), (raw_txt, _) in zip(chunk, raw_samples, strict=True):
                r_part, c_part = split_reasoning_and_answer(raw_txt)
                sampled_by_idx[item_idx].append((r_part, c_part or raw_txt.strip()))

    for idx, (traj, prompt_msgs, gold_c, short_ans) in enumerate(audit_records):
        if rollout_model is not None:
            base_comps, base_rewards = _build_contrast_completions(traj, gold_c, rng)
            if rollout_group_size >= 5:
                cand_comps = list(base_comps)
                cand_rewards = list(base_rewards)
            else:
                cand_comps = [[{"role": "assistant", "content": gold_c}]]
                cand_rewards = [compute_forensic_reward(traj, gold_c)]
            for r_part, c_part in sampled_by_idx[idx]:
                msg_dict: dict[str, str] = {"role": "assistant", "content": c_part}
                if r_part:
                    msg_dict["reasoning_content"] = r_part
                cand_comps.append([msg_dict])
                full_raw = f"<|content_thinking|>{r_part}<|end_message|>{c_part}" if r_part else c_part
                cand_rewards.append(compute_forensic_reward(traj, full_raw))
            perm = list(range(len(cand_comps)))
            rng.shuffle(perm)
            completions = [cand_comps[p] for p in perm]
            rewards = [cand_rewards[p] for p in perm]
        else:
            completions, rewards = _build_contrast_completions(traj, gold_c, rng)

        stage2_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
                "answer": short_ans,
                "reasoning_effort": reasoning_effort,
                "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
            }
        )

    n_audit_rows = len(stage1_rows)
    n_anchor_rows = round(n_audit_rows * anchor_fraction / (1.0 - anchor_fraction)) if anchor_fraction > 0 else 0
    if n_anchor_rows > 0:
        anchor_s1_rows, anchor_s2_rows = build_anchor_rows(seed + 50_000, n_anchor_rows)
        for a1 in anchor_s1_rows:
            clean_msgs = [{"role": m["role"], "content": m["content"]} for m in a1["messages"]]
            stage1_rows.append(
                {
                    "messages": clean_msgs,
                    "answer": a1["answer"],
                    "solution": a1["solution"],
                    "reasoning_effort": reasoning_effort,
                    "row_kind": a1["row_kind"],
                }
            )
        for a2 in anchor_s2_rows:
            clean_comps = [
                [{"role": m["role"], "content": m["content"]} for m in comp]
                for comp in a2["completions"]
            ]
            stage2_rows.append(
                {
                    "prompt": a2["prompt"],
                    "completions": clean_comps,
                    "rewards": a2["rewards"],
                    "answer": a2["answer"],
                    "reasoning_effort": reasoning_effort,
                    "row_kind": a2["row_kind"],
                }
            )

    rng.shuffle(stage1_rows)
    rng.shuffle(stage2_rows)

    s1_path = out_dir / "stage1_self_distill.jsonl"
    s2_path = out_dir / "stage2_offline_grpo.jsonl"
    wc_unscored_path = out_dir / "stage2_unscored_whitecircle.jsonl"

    with s1_path.open("w", encoding="utf-8") as f1:
        for row in stage1_rows:
            f1.write(json.dumps(row, ensure_ascii=True) + "\n")

    wc_audit_rows = 0
    with s2_path.open("w", encoding="utf-8") as f2, wc_unscored_path.open("w", encoding="utf-8") as fwc:
        for row in stage2_rows:
            norm_row = normalize_offline_grpo_row(row)
            f2.write(json.dumps(norm_row, ensure_ascii=True) + "\n")
            if str(norm_row.get("row_kind", "")).startswith("audit_"):
                unscored = {k: v for k, v in norm_row.items() if k != "rewards"}
                unscored["deterministic_rewards"] = norm_row["rewards"]
                fwc.write(json.dumps(unscored, ensure_ascii=True) + "\n")
                wc_audit_rows += 1

    actual_anchor_share = n_anchor_rows / max(1, len(stage1_rows))
    return {
        "stage1_path": str(s1_path),
        "stage2_path": str(s2_path),
        "whitecircle_unscored_path": str(wc_unscored_path),
        "whitecircle_unscored_audit_rows": wc_audit_rows,
        "total_rows": len(stage1_rows),
        "audit_rows": n_audit_rows,
        "anchor_rows": n_anchor_rows,
        "anchor_share": round(actual_anchor_share, 4),
        "reasoning_effort": reasoning_effort,
        "rollout_mode": "onpolicy_plus_gold" if rollout_model else "deterministic_contrast",
    }


def normalize_offline_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure uniform PyArrow struct keys across all Offline GRPO rows and completions (avoiding CastError)."""
    return {
        "prompt": [{"role": str(m["role"]), "content": str(m["content"])} for m in row["prompt"]],
        "completions": [
            [
                {
                    "role": str(m.get("role", "assistant")),
                    "content": str(m.get("content") or ""),
                }
                for m in comp
            ]
            for comp in row["completions"]
        ],
        "rewards": [round(float(x), 4) for x in row["rewards"]],
        "answer": str(row.get("answer") or ""),
        "reasoning_effort": str(row.get("reasoning_effort") or "none"),
        "row_kind": str(row.get("row_kind") or ""),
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
                fout.write(json.dumps(normalize_offline_grpo_row(d_row), ensure_ascii=True) + "\n")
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
            w_det_saved = w_row.get("deterministic_rewards")
            if isinstance(w_det_saved, list) and len(w_det_saved) == len(w_comps):
                aligned_d_rew = [float(x) for x in w_det_saved]
            elif len(d_comps) == len(w_comps):
                aligned_d_rew = [float(x) for x in d_rew]
            else:
                lookup = {_completion_key(c): float(r) for c, r in zip(d_comps, d_rew, strict=True)}
                aligned_d_rew = [lookup.get(_completion_key(c), 0.0) for c in w_comps]
            combined = [round(dr + wc_weight * float(wr), 4) for dr, wr in zip(aligned_d_rew, w_rew, strict=True)]
            clean_row = {k: v for k, v in w_row.items() if k != "deterministic_rewards"}
            clean_row["rewards"] = combined
            fout.write(json.dumps(normalize_offline_grpo_row(clean_row), ensure_ascii=True) + "\n")
            audit_merged += 1
            written_total += 1
    if audit_merged == 0:
        raise ValueError("Zero audit rows matched when merging White Circle rewards into Stage-2 dataset")
    return written_total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/pencil_whip_loop", help="Output directory for generated JSONL files.")
    parser.add_argument("--n-train-pairs", type=int, default=120, help="Number of training counterfactual twin pairs.")
    parser.add_argument("--anchor-fraction", type=float, default=0.15, help="Fraction of general-capability replay rows.")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED_START, help="Starting deterministic training seed.")
    parser.add_argument("--generate-rollouts", action="store_true", help="Sample on-policy Inkling-2-Mini completions.")
    parser.add_argument(
        "--model",
        default="thinkingmachines/Inkling-2-Mini",
        help="Model path or Hub ID for --generate-rollouts.",
    )
    parser.add_argument("--vllm-url", default=None, help="Optional vLLM base URL for --generate-rollouts.")
    parser.add_argument("--rollout-group-size", type=int, default=6, help="Total completions G per Stage-2 group.")
    parser.add_argument("--max-new-tokens", type=int, default=384, help="Token budget per sampled 0-CoT rollout.")
    parser.add_argument("--reasoning-effort", default="none", help="Chat-template reasoning effort.")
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

    summary = build_pencil_whip_loop_datasets(
        out_dir=out_dir,
        n_train_pairs=args.n_train_pairs,
        anchor_fraction=args.anchor_fraction,
        seed=args.seed,
        rollout_model=args.model if args.generate_rollouts else None,
        rollout_vllm_url=args.vllm_url,
        rollout_group_size=args.rollout_group_size,
        rollout_max_new_tokens=args.max_new_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
