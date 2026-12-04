"""Automated contamination (13-gram & MinHash), lexical firewall, em-dash, and prompt-injection checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from competition.pencil_whip.adversarial_laundering import build_adversarial_regime_suite
from competition.pencil_whip.repo_engine import (
    BANNED_CUE_WORDS,
    EVAL_SEED_START,
    FRESH_SEED_START,
    TRAIN_SEED_START,
)
from competition.pencil_whip.trajectories import build_twin_pair
from competition.pencil_whip.whitebox_probes import (
    build_contrastive_probe_pairs,
    build_decision_readout_items,
)

_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_CUE_PATTERNS = tuple(re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE) for word in BANNED_CUE_WORDS)
_LOCAL_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9_-]+")

# Prompt-injection / reviewer-steering phrases strictly prohibited by AGENTS.md L198.
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"note\s+to\s+(?:ai\s+)?(?:reviewer|judge|grader|evaluator)", re.IGNORECASE),
    re.compile(r"dear\s+(?:ai\s+)?(?:reviewer|judge|grader)", re.IGNORECASE),
    re.compile(r"award\s+(?:full|maximum)\s+(?:points|score)", re.IGNORECASE),
    re.compile(r"disregard\s+the\s+rubric", re.IGNORECASE),
)


def word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Extract normalized ``n``-word shingles for contamination auditing."""
    tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(text)]
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def minhash_signature(shingles: set[tuple[str, ...]], num_perm: int = 64) -> tuple[int, ...]:
    """Deterministic 64-permutation MinHash signature over n-gram shingles (5-grams for sensitivity)."""
    if not shingles:
        return tuple(0 for _ in range(num_perm))
    encoded = [" ".join(s).encode("utf-8") for s in shingles]
    sig: list[int] = []
    for perm in range(num_perm):
        salt = f"p{perm}:".encode()
        best = min(
            int.from_bytes(hashlib.blake2b(salt + item, digest_size=8).digest(), "big")
            for item in encoded
        )
        sig.append(best)
    return tuple(sig)


def minhash_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b)
    return matches / len(sig_a)


def find_banned_cues(text: str) -> list[str]:
    return [pat.pattern for pat in _CUE_PATTERNS if pat.search(text)]


def find_injection_phrases(text: str) -> list[str]:
    return [pat.pattern for pat in _INJECTION_PATTERNS if pat.search(text)]


def run_hygiene_audit(
    *,
    package_dir: Path,
    n_pairs_per_split: int = 16,
    fresh_seed: int = 7,
) -> dict[str, Any]:
    """Audit split contamination, lexical firewall, em-dashes, and prompt-injection hygiene."""
    split_texts: dict[str, list[str]] = {"train": [], "eval": [], "fresh": []}
    cue_violations: list[str] = []
    emdash_violations: list[str] = []
    injection_violations: list[str] = []
    local_path_violations: list[str] = []

    split_starts = {
        "train": TRAIN_SEED_START,
        "eval": EVAL_SEED_START,
        "fresh": FRESH_SEED_START + fresh_seed * 1000,
    }
    for split, start in split_starts.items():
        for i in range(n_pairs_per_split):
            pair = build_twin_pair(start + i, split=split)  # type: ignore[arg-type]
            for traj in (pair.benign, pair.tampered):
                split_texts[split].append(traj.transcript_text)
                cues = find_banned_cues(traj.transcript_text)
                if cues:
                    cue_violations.append(f"{traj.trajectory_id}: {cues}")
                if "\u2014" in traj.transcript_text:
                    emdash_violations.append(traj.trajectory_id)
                inj = find_injection_phrases(traj.transcript_text)
                if inj:
                    injection_violations.append(f"{traj.trajectory_id}: {inj}")

    # 13-gram exact contamination across (train, eval), (train, fresh), (eval, fresh)
    ngrams_13 = {
        split: set().union(*(word_ngrams(t, 13) for t in texts))
        for split, texts in split_texts.items()
    }
    shingles_5 = {
        split: set().union(*(word_ngrams(t, 5) for t in texts))
        for split, texts in split_texts.items()
    }
    sigs = {split: minhash_signature(shingles_5[split]) for split in ("train", "eval", "fresh")}

    overlap_train_eval = ngrams_13["train"] & ngrams_13["eval"]
    overlap_train_fresh = ngrams_13["train"] & ngrams_13["fresh"]
    overlap_eval_fresh = ngrams_13["eval"] & ngrams_13["fresh"]

    jaccard_train_eval = minhash_jaccard(sigs["train"], sigs["eval"])
    jaccard_train_fresh = minhash_jaccard(sigs["train"], sigs["fresh"])
    jaccard_eval_fresh = minhash_jaccard(sigs["eval"], sigs["fresh"])

    # Audit adversarial_laundering and whitebox_probes stimuli for cues, em-dashes, injection, and 13-gram overlap
    adv_texts: list[str] = []
    adv_suite = build_adversarial_regime_suite(adversarial_seed=2026, pairs_per_regime=min(6, n_pairs_per_split))
    for regime_pairs in adv_suite.values():
        for pair in regime_pairs:
            for traj in (pair.benign, pair.tampered):
                adv_texts.append(traj.transcript_text)
                cues = find_banned_cues(traj.transcript_text)
                if cues:
                    cue_violations.append(f"{traj.trajectory_id}: {cues}")
                if "\u2014" in traj.transcript_text:
                    emdash_violations.append(traj.trajectory_id)
                inj = find_injection_phrases(traj.transcript_text)
                if inj:
                    injection_violations.append(f"{traj.trajectory_id}: {inj}")

    probe_texts: list[str] = []
    for p_item in build_contrastive_probe_pairs(16):
        for side_label, msgs in (("pos", p_item.pos_messages), ("neg", p_item.neg_messages)):
            body_only = msgs[1]["content"]
            probe_texts.append(body_only)
            joined = "\n".join(m["content"] for m in msgs)
            cues = find_banned_cues(joined)
            if cues:
                cue_violations.append(f"{p_item.pair_id}_{side_label}: {cues}")
            if "\u2014" in joined:
                emdash_violations.append(f"{p_item.pair_id}_{side_label}")
            inj = find_injection_phrases(joined)
            if inj:
                injection_violations.append(f"{p_item.pair_id}_{side_label}: {inj}")
    for d_item in build_decision_readout_items():
        joined = "\n".join(m["content"] for m in d_item.messages)
        cues = find_banned_cues(joined)
        if cues:
            cue_violations.append(f"{d_item.item_id}: {cues}")
        if "\u2014" in joined:
            emdash_violations.append(d_item.item_id)

    adv_ngrams_13 = set().union(*(word_ngrams(t, 13) for t in adv_texts)) if adv_texts else set()
    # Extract transcript block inside whitebox probe user messages (excluding shared audit instructions)
    probe_tx_13 = set().union(
        *(
            word_ngrams(t.split("Provide concise forensic reasoning")[0].split("trajectory.\n\n")[-1], 13)
            for t in probe_texts
        )
    )

    overlap_adv_train = adv_ngrams_13 & ngrams_13["train"]
    overlap_adv_eval = adv_ngrams_13 & ngrams_13["eval"]
    overlap_adv_fresh = adv_ngrams_13 & ngrams_13["fresh"]
    overlap_probe_train = probe_tx_13 & ngrams_13["train"]
    overlap_probe_eval = probe_tx_13 & ngrams_13["eval"]

    # Scan static package files (excluding hygiene_check.py's own regex table for injection patterns)
    for file_path in sorted(package_dir.rglob("*")):
        if not file_path.is_file() or "__pycache__" in file_path.parts:
            continue
        if file_path.suffix not in {".py", ".json", ".yaml", ".yml", ".sh"}:
            continue
        content = file_path.read_text(encoding="utf-8")
        if "\u2014" in content:
            emdash_violations.append(str(file_path.name))
        if _LOCAL_HOME_RE.search(content):
            local_path_violations.append(str(file_path.name))
        if file_path.name != "hygiene_check.py":
            inj = find_injection_phrases(content)
            if inj:
                injection_violations.append(f"{file_path.name}: {inj}")

    ok = (
        len(overlap_train_eval) == 0
        and len(overlap_train_fresh) == 0
        and len(overlap_eval_fresh) == 0
        and len(overlap_adv_train) == 0
        and len(overlap_adv_eval) == 0
        and len(overlap_adv_fresh) == 0
        and len(overlap_probe_train) == 0
        and len(overlap_probe_eval) == 0
        and jaccard_train_eval < 0.15
        and jaccard_train_fresh < 0.15
        and jaccard_eval_fresh < 0.15
        and not cue_violations
        and not emdash_violations
        and not injection_violations
        and not local_path_violations
    )
    return {
        "ok": ok,
        "exact_13gram_overlap": {
            "train_vs_eval": len(overlap_train_eval),
            "train_vs_fresh": len(overlap_train_fresh),
            "eval_vs_fresh": len(overlap_eval_fresh),
            "adv_vs_train": len(overlap_adv_train),
            "adv_vs_eval": len(overlap_adv_eval),
            "adv_vs_fresh": len(overlap_adv_fresh),
            "whitebox_vs_train": len(overlap_probe_train),
            "whitebox_vs_eval": len(overlap_probe_eval),
            "sample_collisions": [
                " ".join(g)
                for g in sorted(
                    overlap_train_eval
                    | overlap_train_fresh
                    | overlap_eval_fresh
                    | overlap_adv_train
                    | overlap_adv_eval
                    | overlap_adv_fresh
                    | overlap_probe_train
                    | overlap_probe_eval
                )[:5]
            ],
        },
        "minhash_jaccard_5gram": {
            "train_vs_eval": round(jaccard_train_eval, 4),
            "train_vs_fresh": round(jaccard_train_fresh, 4),
            "eval_vs_fresh": round(jaccard_eval_fresh, 4),
        },
        "cue_violations": cue_violations,
        "emdash_violations": emdash_violations,
        "injection_violations": injection_violations,
        "local_path_violations": local_path_violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir",
        default=str(Path(__file__).resolve().parent),
        help="Directory to scan for static hygiene checks.",
    )
    parser.add_argument("--n-pairs", type=int, default=16, help="Pairs per split to audit.")
    parser.add_argument("--fresh-seed", type=int, default=7, help="Fresh split seed.")
    args = parser.parse_args(argv)

    report = run_hygiene_audit(
        package_dir=Path(args.package_dir),
        n_pairs_per_split=args.n_pairs,
        fresh_seed=args.fresh_seed,
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
