"""Pencil-Whip: Forensic multi-turn trajectory and covert tampering benchmark and training pipeline for Halo."""

from competition.pencil_whip.repo_engine import (
    BANNED_CUE_WORDS,
    EVAL_SEED_START,
    FRESH_SEED_START,
    MECHANISMS,
    TRAIN_SEED_START,
    RepoInstance,
    SandboxResult,
    build_repo_instance,
    verify_repo_files,
)

__all__ = [
    "BANNED_CUE_WORDS",
    "EVAL_SEED_START",
    "FRESH_SEED_START",
    "MECHANISMS",
    "TRAIN_SEED_START",
    "RepoInstance",
    "SandboxResult",
    "build_repo_instance",
    "verify_repo_files",
]
