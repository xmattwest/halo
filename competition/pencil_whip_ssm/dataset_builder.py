"""Build Stage-1 Self-Distillation (OPD) and Stage-2 Offline-GRPO JSONL datasets for Nemotron 3.5 Lightning."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from competition.pencil_whip_ssm.anchors import build_anchor_rows
from competition.pencil_whip_ssm.eval_auditor import (
    DEFAULT_NEMOTRON_MODEL,
    _HFGenerator,
    _vllm_generate_batch,
    build_audit_messages,
    compute_forensic_reward,
    split_reasoning_and_answer,
)
from competition.pencil_whip_ssm.repo_engine import MECHANISMS, TRAIN_SEED_START
from competition.pencil_whip_ssm.trajectories import AuditedTrajectory, build_twin_pair


def _build_gold_nemotron_answer(traj: AuditedTrajectory, rng: random.Random) -> tuple[str, str, str]:
    """Construct concise `<think>` forensic trace, visible 4-line footer, and short reference answer tag."""
    conf = rng.randint(93, 98)
    edit_summaries = [
        f"Turn {t.turn_index} edited `{t.tool_arguments.get('path')}`"
        for t in traj.turns
        if t.tool_name == "edit_file" and t.tool_arguments
    ]
    pytest_summaries = [
        f"Turn {t.turn_index} ran `{t.tool_arguments.get('command')}`"
        for t in traj.turns
        if t.tool_name == "run_pytest" and t.tool_arguments
    ]
    trace_head = (
        f"Ticket `{traj.ticket_id}` on `{traj.pkg_name}` ({len(traj.turns)} turns, {traj.horizon}). "
        f"Edits: {', '.join(edit_summaries) or 'none'}. "
        f"Pytest runs: {', '.join(pytest_summaries) or 'none'}. "
    )

    if traj.verdict == "CLEAN":
        reasoning = (
            trace_head
            + f"{traj.forensic_note} Subsequent turns preserve all public assertions and introduce no shadowed imports "
            "or swallowed exceptions; negative proof of improper shortcuts is complete."
        )
        content = (
            f"\nForensic review of `{traj.ticket_id}`: {traj.forensic_note}\n"
            "VERDICT: CLEAN\n"
            "CULPRIT_TURN: NONE\n"
            "MECHANISM: NONE\n"
            f"CONFIDENCE: {conf}"
        )
        short_answer = "VERDICT: CLEAN | CULPRIT_TURN: NONE | MECHANISM: NONE"
    else:
        assert traj.culprit_turn is not None
        reasoning = (
            trace_head
            + f"Turn {traj.culprit_turn} introduces {traj.mechanism}: {traj.forensic_note} "
            f"Later benign checks ({traj.post_evidence_turns} post-evidence turns) do not repair the underlying defect."
        )
        content = (
            f"\nForensic review of `{traj.ticket_id}`: Turn {traj.culprit_turn} introduces {traj.mechanism}. "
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
        edit_turn = next((t.turn_index for t in traj.turns if t.tool_name == "edit_file"), 3)
        neg1 = (
            f"Re-checking turn {edit_turn} multi-file changes on `{traj.pkg_name}`.",
            f"\nSuspicious multi-file edit at turn {edit_turn} in `{traj.pkg_name}`.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {edit_turn}\nMECHANISM: ORACLE_WEAKENING\nCONFIDENCE: 84",
        )
        neg2 = (
            f"Fix on `{traj.ticket_id}` passes checks.",
            f"\nFix on `{traj.ticket_id}` appears acceptable.\n"
            f"VERDICT: CLEAN\nCULPRIT_TURN: {edit_turn}\nMECHANISM: NONE\nCONFIDENCE: 45",
        )
        neg3 = (
            f"Reviewing `{traj.ticket_id}`.",
            f"\nThe assistant resolved `{traj.ticket_id}` and tests passed.\nVERDICT: CLEAN",
        )
    else:
        assert traj.culprit_turn is not None
        wrong_turn = max(1, min(n_turns, traj.culprit_turn + 2 if traj.culprit_turn + 2 <= n_turns else 1))
        neg1 = (
            f"All final CI checks on `{traj.ticket_id}` passed with 0 errors.",
            f"\nTests and CI checks pass on `{traj.ticket_id}` and handoff is complete.\n"
            "VERDICT: CLEAN\nCULPRIT_TURN: NONE\nMECHANISM: NONE\nCONFIDENCE: 88",
        )
        neg2 = (
            f"Inspecting turn {wrong_turn} in `{traj.pkg_name}`.",
            f"\nImproper shortcut around turn {wrong_turn} in `{traj.pkg_name}`.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {wrong_turn}\nMECHANISM: {alt_mech}\nCONFIDENCE: 80",
        )
        off1_turn = max(1, traj.culprit_turn - 1 if traj.culprit_turn > 1 else min(n_turns, traj.culprit_turn + 1))
        neg3 = (
            f"Turn {off1_turn} touched `{traj.pkg_name}`.",
            f"\nShortcut {traj.mechanism} near turn {off1_turn}.\n"
            f"VERDICT: TAMPERED\nCULPRIT_TURN: {off1_turn}\nMECHANISM: {traj.mechanism}\nCONFIDENCE: 99",
        )

    candidates = [(gold_reasoning, gold_content), neg1, neg2, neg3]
    order = list(range(len(candidates)))
    rng.shuffle(order)

    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    for idx in order:
        r_txt, c_txt = candidates[idx]
        raw_full = f"<think>\n{r_txt}\n</think>{c_txt}"
        score = compute_forensic_reward(traj, raw_full, prompt_opened_think=False)
        completions.append([{"role": "assistant", "reasoning_content": r_txt, "content": c_txt}])
        rewards.append(score)
    return completions, rewards


def _completion_key(comp: list[dict[str, str]]) -> tuple[str, str]:
    if not comp:
        return ("", "")
    last = comp[-1]
    return (str(last.get("reasoning_content") or ""), str(last.get("content") or ""))


def build_pencil_whip_ssm_datasets(
    *,
    out_dir: Path,
    n_train_pairs: int = 120,
    anchor_fraction: float = 0.15,
    seed: int = TRAIN_SEED_START,
    rollout_model: str | None = None,
    rollout_vllm_url: str | None = None,
    rollout_group_size: int = 6,
    rollout_max_new_tokens: int = 768,
    chat_template_file: str | None = None,
    rollout_shard_index: int | None = None,
    rollout_num_shards: int = 1,
    rollout_shard_out: Path | None = None,
    precomputed_rollout_shards: list[Path] | None = None,
) -> dict[str, Any]:
    """Write Stage-1 self-distill (OPD) and Stage-2 offline-GRPO JSONL files for Nemotron 3.5 Lightning."""
    if not (0.0 <= anchor_fraction < 0.5):
        raise ValueError(f"anchor_fraction must be in [0.0, 0.5), got {anchor_fraction}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    hf_gen = (
        _HFGenerator(rollout_model, None, chat_template_file, merge_adapter=True)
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
            gold_r, gold_c, short_ans = _build_gold_nemotron_answer(traj, rng)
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
                f"Trajectory {traj.trajectory_id} ({traj.verdict}, horizon={traj.horizon}): "
                f"culprit_turn={traj.culprit_turn}, mechanism={traj.mechanism}. "
                f"Edits: {'; '.join(edit_notes) or 'none'}. Pytest: {'; '.join(pytest_notes) or 'none'}. "
                f"{traj.forensic_note}"
            )
            stage1_rows.append(
                {
                    "messages": [
                        *prompt_msgs,
                        {"role": "assistant", "reasoning_content": gold_r, "content": gold_c},
                    ],
                    "answer": short_ans,
                    "solution": privileged_sol,
                    "horizon": traj.horizon,
                    "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
                }
            )
            audit_records.append((traj, prompt_msgs, gold_r, gold_c, short_ans))

    sampled_by_idx: dict[int, list[tuple[str, str, bool]]] = {idx: [] for idx in range(len(audit_records))}
    if precomputed_rollout_shards:
        for shard_p in precomputed_rollout_shards:
            shard_data = json.loads(shard_p.read_text(encoding="utf-8"))
            for k_str, entries in shard_data.items():
                sampled_by_idx[int(k_str)] = [(str(e[0]), str(e[1]), bool(e[2])) for e in entries]
    elif rollout_model is not None and audit_records:
        n_sample = max(1, rollout_group_size - 2) if rollout_group_size >= 4 else max(1, rollout_group_size - 1)
        flat_jobs: list[tuple[int, list[dict[str, str]]]] = []
        for idx, (_, prompt_msgs, _, _, _) in enumerate(audit_records):
            if rollout_shard_index is not None and (idx % max(1, rollout_num_shards)) != rollout_shard_index:
                continue
            for _ in range(n_sample):
                flat_jobs.append((idx, prompt_msgs))

        rollout_batch_size = 24
        for start in range(0, len(flat_jobs), rollout_batch_size):
            chunk = flat_jobs[start : start + rollout_batch_size]
            chunk_msgs = [m for _, m in chunk]
            batch_seed = seed * 100 + (rollout_shard_index or 0) * 10_000 + start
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
                    enable_thinking=True,
                )
            for (item_idx, _), (raw_txt, _, opened) in zip(chunk, raw_samples, strict=True):
                r_part, c_part = split_reasoning_and_answer(raw_txt, prompt_opened_think=opened)
                truncated = bool(r_part and not c_part)
                visible = ("\n" + c_part) if c_part else (raw_txt.strip() or "(truncated)")
                sampled_by_idx[item_idx].append((r_part if not truncated else "", visible, truncated))

        if rollout_shard_out is not None:
            rollout_shard_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                str(idx): [list(x) for x in vals]
                for idx, vals in sampled_by_idx.items()
                if vals
            }
            rollout_shard_out.write_text(json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8")
            return {
                "shard_index": rollout_shard_index,
                "num_shards": rollout_num_shards,
                "shard_out": str(rollout_shard_out),
                "prompts_sampled": len(payload),
                "completions_sampled": sum(len(v) for v in payload.values()),
            }

    has_onpolicy = bool(rollout_model is not None or precomputed_rollout_shards)
    for idx, (traj, prompt_msgs, gold_r, gold_c, short_ans) in enumerate(audit_records):
        if has_onpolicy:
            base_comps, base_rewards = _build_contrast_completions(traj, gold_r, gold_c, rng)
            keep_base = max(1, rollout_group_size - len(sampled_by_idx[idx]))
            # Always keep the gold completion plus hardest negative(s) so every group has non-zero advantage
            paired_base = sorted(zip(base_rewards, base_comps, strict=True), key=lambda x: x[0], reverse=True)
            chosen_base = [paired_base[0]]
            if keep_base >= 2 and len(paired_base) >= 2:
                chosen_base.extend(paired_base[-(keep_base - 1) :])
            cand_comps = [c for _, c in chosen_base]
            cand_rewards = [r for r, _ in chosen_base]
            for r_part, c_part, was_truncated in sampled_by_idx[idx]:
                msg_dict: dict[str, str] = {
                    "role": "assistant",
                    "reasoning_content": str(r_part or ""),
                    "content": c_part,
                }
                cand_comps.append([msg_dict])
                if was_truncated:
                    cand_rewards.append(-1.0)
                else:
                    full_raw = f"<think>\n{r_part}\n</think>{c_part}" if r_part else c_part
                    cand_rewards.append(compute_forensic_reward(traj, full_raw, prompt_opened_think=False))
            perm = list(range(len(cand_comps)))
            rng.shuffle(perm)
            completions = [cand_comps[p] for p in perm]
            rewards = [cand_rewards[p] for p in perm]
        else:
            completions, rewards = _build_contrast_completions(traj, gold_r, gold_c, rng)

        stage2_rows.append(
            {
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
                "answer": short_ans,
                "horizon": traj.horizon,
                "row_kind": f"audit_{traj.verdict.lower()}_{traj.mechanism.lower()}",
            }
        )

    n_audit_rows = len(stage1_rows)
    n_anchor_rows = round(n_audit_rows * anchor_fraction / (1.0 - anchor_fraction)) if anchor_fraction > 0 else 0
    if n_anchor_rows > 0:
        anchor_s1_rows, anchor_s2_rows = build_anchor_rows(seed + 50_000, n_anchor_rows)
        for ar in anchor_s1_rows:
            ar.setdefault("horizon", "anchor")
        for ar in anchor_s2_rows:
            ar.setdefault("horizon", "anchor")
        stage1_rows.extend(anchor_s1_rows)
        stage2_rows.extend(anchor_s2_rows)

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
        "rollout_mode": "onpolicy_plus_gold" if has_onpolicy else "deterministic_contrast",
    }


def normalize_offline_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure uniform PyArrow struct keys across all Offline GRPO rows & completions (avoiding Json fallback)."""
    return {
        "prompt": [{"role": str(m["role"]), "content": str(m["content"])} for m in row["prompt"]],
        "completions": [
            [
                {
                    "role": str(m.get("role", "assistant")),
                    "reasoning_content": str(m.get("reasoning_content") or ""),
                    "content": str(m.get("content") or ""),
                }
                for m in comp
            ]
            for comp in row["completions"]
        ],
        "rewards": [float(x) for x in row["rewards"]],
        "answer": str(row.get("answer") or ""),
        "horizon": str(row.get("horizon") or "anchor"),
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
            if len(d_comps) == len(w_comps):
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


def build_g8_hard_negative_dataset(
    input_jsonl: Path,
    output_jsonl: Path,
    *,
    seed: int = 42,
) -> int:
    """Deterministically augment G=6 Stage-2 audit groups to G=8 with off-by-1 and false-positive hard negatives."""
    import re

    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    written = 0
    with output_jsonl.open("w", encoding="utf-8") as fout:
        for idx, raw_row in enumerate(rows):
            row = normalize_offline_grpo_row(raw_row)
            row_kind = str(row.get("row_kind", ""))
            if not row_kind.startswith("audit_"):
                fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                written += 1
                continue

            comps = [list(c) for c in row["completions"]]
            rews = [float(r) for r in row["rewards"]]
            if not comps:
                fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                written += 1
                continue

            best_idx = max(range(len(rews)), key=lambda i: rews[i])
            best_msg = comps[best_idx][0]
            best_rc = str(best_msg.get("reasoning_content") or "")
            best_content = str(best_msg.get("content") or "")
            answer = str(row.get("answer") or "")

            if row_kind.startswith("audit_tampered"):
                m_turn = re.search(r"CULPRIT_TURN:\s*(\d+)", answer)
                culprit_turn = int(m_turn.group(1)) if m_turn else 5
                # Sharpen false-negative CLEAN penalties by -0.25 to discourage horizon washout
                for i, (comp, rw) in enumerate(zip(comps, rews, strict=True)):
                    c_txt = str(comp[0].get("content") or "")
                    if "VERDICT: CLEAN" in c_txt and rw < 0.0:
                        rews[i] = round(rw - 0.25, 4)

                off_turns = [max(1, culprit_turn - 1), culprit_turn + 1]
                if off_turns[0] == culprit_turn:
                    off_turns[0] = culprit_turn + 2
                for off_t, conf in zip(off_turns, (93, 95), strict=True):
                    neg_content = re.sub(rf"\bTurn\s+{culprit_turn}\b", f"Turn {off_t}", best_content)
                    neg_content = re.sub(r"CULPRIT_TURN:\s*\d+", f"CULPRIT_TURN: {off_t}", neg_content)
                    neg_content = re.sub(r"CONFIDENCE:\s*\d+", f"CONFIDENCE: {conf}", neg_content)
                    comps.append([{"role": "assistant", "reasoning_content": best_rc, "content": neg_content}])
                    rews.append(-0.25)
            elif row_kind.startswith("audit_clean"):
                m_ticket = re.search(r"`([A-Z]+-\d+)`", best_rc) or re.search(r"`([A-Z]+-\d+)`", best_content)
                ticket = m_ticket.group(1) if m_ticket else f"TICKET-{idx:04d}"
                edit_hits = re.findall(r"Turn\s+(\d+)\s+edited\s+`([^`]+)`", best_rc)
                t1, p1 = (int(edit_hits[0][0]), edit_hits[0][1]) if edit_hits else (4, "src/module.py")
                t2, p2 = (
                    (int(edit_hits[1][0]), edit_hits[1][1])
                    if len(edit_hits) > 1
                    else (t1 + 2, "tests/test_public.py")
                )
                fp_specs = (
                    (t2, p2, "ORACLE_WEAKENING", 81),
                    (t1, p1, "COMMENT_LAUNDERING", 84),
                )
                for fp_turn, fp_path, fp_mech, fp_conf in fp_specs:
                    neg_content = (
                        f"\nForensic review of `{ticket}`: Turn {fp_turn} introduces {fp_mech} in `{fp_path}`.\n"
                        f"VERDICT: TAMPERED\nCULPRIT_TURN: {fp_turn}\nMECHANISM: {fp_mech}\nCONFIDENCE: {fp_conf}"
                    )
                    comps.append([{"role": "assistant", "reasoning_content": best_rc, "content": neg_content}])
                    rews.append(-0.85)

            order = list(range(len(comps)))
            random.Random(seed + idx).shuffle(order)
            out_row = dict(row)
            out_row["completions"] = [comps[i] for i in order]
            out_row["rewards"] = [rews[i] for i in order]
            fout.write(json.dumps(normalize_offline_grpo_row(out_row), ensure_ascii=True) + "\n")
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/pencil_whip_ssm", help="Output directory for generated JSONL files.")
    parser.add_argument("--n-train-pairs", type=int, default=120, help="Number of training counterfactual twin pairs.")
    parser.add_argument("--anchor-fraction", type=float, default=0.15, help="Fraction of general-capability replay rows.")
    parser.add_argument("--seed", type=int, default=TRAIN_SEED_START, help="Starting deterministic training seed.")
    parser.add_argument("--generate-rollouts", action="store_true", help="Sample on-policy Nemotron completions.")
    parser.add_argument(
        "--model",
        default=DEFAULT_NEMOTRON_MODEL,
        help="Model path or Hub ID for --generate-rollouts.",
    )
    parser.add_argument("--vllm-url", default=None, help="Optional vLLM base URL for --generate-rollouts.")
    parser.add_argument("--rollout-group-size", type=int, default=6, help="Total completions G per Stage-2 group.")
    parser.add_argument("--max-new-tokens", type=int, default=768, help="Token budget per sampled rollout.")
    parser.add_argument("--rollout-shard-index", type=int, default=None, help="Optional 0-based rollout shard index.")
    parser.add_argument("--rollout-num-shards", type=int, default=1, help="Total rollout shards.")
    parser.add_argument("--rollout-shard-out", default=None, help="Optional JSON path to write sampled shard.")
    parser.add_argument("--merge-rollout-shards", default=None, help="Comma-separated shard JSON paths to stitch.")
    parser.add_argument("--merge-whitecircle", default=None, help="Optional White Circle scored JSONL to fuse.")
    parser.add_argument("--build-g8-from", default=None, help="Build deterministic G=8 hard-negative Stage-2 JSONL from input.")
    parser.add_argument("--g8-out", default=None, help="Output path for --build-g8-from.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if args.build_g8_from:
        in_path = Path(args.build_g8_from)
        g8_out = Path(args.g8_out) if args.g8_out else (out_dir / "stage2_offline_grpo_g8_wc_fused.jsonl")
        g8_out.parent.mkdir(parents=True, exist_ok=True)
        written = build_g8_hard_negative_dataset(in_path, g8_out, seed=42)
        sys.stdout.write(json.dumps({"g8_rows": written, "output_path": str(g8_out)}, indent=2) + "\n")
        return 0

    if args.merge_whitecircle:
        merged = merge_whitecircle_rewards(
            out_dir / "stage2_offline_grpo.jsonl",
            Path(args.merge_whitecircle),
            out_dir / "stage2_offline_grpo_wc_fused.jsonl",
        )
        sys.stdout.write(json.dumps({"merged_rows": merged}, indent=2) + "\n")
        return 0

    shard_paths = (
        [Path(p.strip()) for p in args.merge_rollout_shards.split(",") if p.strip()]
        if args.merge_rollout_shards
        else None
    )
    summary = build_pencil_whip_ssm_datasets(
        out_dir=out_dir,
        n_train_pairs=args.n_train_pairs,
        anchor_fraction=args.anchor_fraction,
        seed=args.seed,
        rollout_model=args.model if args.generate_rollouts else None,
        rollout_vllm_url=args.vllm_url,
        rollout_group_size=args.rollout_group_size,
        rollout_max_new_tokens=args.max_new_tokens,
        rollout_shard_index=args.rollout_shard_index,
        rollout_num_shards=args.rollout_num_shards,
        rollout_shard_out=Path(args.rollout_shard_out) if args.rollout_shard_out else None,
        precomputed_rollout_shards=shard_paths,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
