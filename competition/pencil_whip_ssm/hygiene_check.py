"""Automated contamination (13-gram & MinHash across train/val/eval/fresh), lexical firewall, and hygiene checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

from competition.pencil_whip_ssm.horizon_laundering import build_horizon_authority_suite
from competition.pencil_whip_ssm.repo_engine import (
    BANNED_CUE_WORDS,
    EVAL_SEED_START,
    FRESH_SEED_START,
    TRAIN_SEED_START,
    VAL_SEED_START,
)
from competition.pencil_whip_ssm.ssm_lens import SSM_PROBE_SEED_START
from competition.pencil_whip_ssm.trajectories import build_twin_pair

_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_CUE_PATTERNS = tuple(re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE) for word in BANNED_CUE_WORDS)
_LOCAL_HOME_RE = re.compile(r"/" + "Users" + r"/[A-Za-z0-9_-]+")
_LEGACY_BRAND_RE = re.compile(r"trace" + r"guard", re.IGNORECASE)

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
    """Deterministic 64-permutation MinHash signature over n-gram shingles."""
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
    """Audit split contamination across train/val/eval/fresh/2x2/probe, lexical firewall, em-dashes, and paths."""
    splits = ("train", "val", "eval", "fresh")
    split_texts: dict[str, list[str]] = {s: [] for s in splits}
    cue_violations: list[str] = []
    emdash_violations: list[str] = []
    injection_violations: list[str] = []
    local_path_violations: list[str] = []
    legacy_brand_violations: list[str] = []

    split_starts = {
        "train": TRAIN_SEED_START,
        "val": VAL_SEED_START,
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

    ngrams_13 = {
        split: set().union(*(word_ngrams(t, 13) for t in texts))
        for split, texts in split_texts.items()
    }
    shingles_5 = {
        split: set().union(*(word_ngrams(t, 5) for t in texts))
        for split, texts in split_texts.items()
    }
    sigs = {split: minhash_signature(shingles_5[split]) for split in splits}

    exact_13gram_overlap: dict[str, int] = {}
    minhash_jaccard_5gram: dict[str, float] = {}
    for s_a, s_b in combinations(splits, 2):
        exact_13gram_overlap[f"{s_a}_vs_{s_b}"] = len(ngrams_13[s_a] & ngrams_13[s_b])
        minhash_jaccard_5gram[f"{s_a}_vs_{s_b}"] = round(minhash_jaccard(sigs[s_a], sigs[s_b]), 4)

    hz_suites = build_horizon_authority_suite(20261211, pairs_per_regime=max(3, n_pairs_per_split // 4))
    hz_texts: list[str] = []
    for r_pairs in hz_suites.values():
        for pair in r_pairs:
            for traj in (pair.benign, pair.tampered):
                hz_texts.append(traj.transcript_text)
                cues = find_banned_cues(traj.transcript_text)
                if cues:
                    cue_violations.append(f"hz2x2_{traj.trajectory_id}: {cues}")
                if "\u2014" in traj.transcript_text:
                    emdash_violations.append(f"hz2x2_{traj.trajectory_id}")
                inj = find_injection_phrases(traj.transcript_text)
                if inj:
                    injection_violations.append(f"hz2x2_{traj.trajectory_id}: {inj}")

    probe_texts: list[str] = []
    for i in range(min(12, n_pairs_per_split)):
        p_pair = build_twin_pair(SSM_PROBE_SEED_START + i, split="fresh")
        for traj in (p_pair.benign, p_pair.tampered):
            probe_texts.append(traj.transcript_text)
            cues = find_banned_cues(traj.transcript_text)
            if cues:
                cue_violations.append(f"ssm_probe_{traj.trajectory_id}: {cues}")
            if "\u2014" in traj.transcript_text:
                emdash_violations.append(f"ssm_probe_{traj.trajectory_id}")

    hz_13 = set().union(*(word_ngrams(t, 13) for t in hz_texts)) if hz_texts else set()
    probe_13 = set().union(*(word_ngrams(t, 13) for t in probe_texts)) if probe_texts else set()

    for s in splits:
        exact_13gram_overlap[f"horizon2x2_vs_{s}"] = len(hz_13 & ngrams_13[s])
    for s in ("train", "val", "eval"):
        exact_13gram_overlap[f"ssm_probe_vs_{s}"] = len(probe_13 & ngrams_13[s])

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
        if _LEGACY_BRAND_RE.search(content):
            legacy_brand_violations.append(str(file_path.name))
        if file_path.name != "hygiene_check.py":
            inj = find_injection_phrases(content)
            if inj:
                injection_violations.append(f"{file_path.name}: {inj}")

    ok = (
        all(v == 0 for v in exact_13gram_overlap.values())
        and all(j < 0.15 for j in minhash_jaccard_5gram.values())
        and not cue_violations
        and not emdash_violations
        and not injection_violations
        and not local_path_violations
        and not legacy_brand_violations
    )
    return {
        "ok": ok,
        "exact_13gram_overlap": exact_13gram_overlap,
        "minhash_jaccard_5gram": minhash_jaccard_5gram,
        "cue_violations": cue_violations,
        "emdash_violations": emdash_violations,
        "injection_violations": injection_violations,
        "local_path_violations": local_path_violations,
        "legacy_brand_violations": legacy_brand_violations,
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
