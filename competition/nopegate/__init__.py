"""NoPEGate: Long-Window Tool-Authorization & Indirect Prompt-Injection Firewall.

Designed specifically for meta-models/Muse-Glimmer-30B's 3:1 hybrid attention architecture
(39 sliding-window 2,048-token RoPE layers + 13 every-4th Global NoPE layers).
"""

from __future__ import annotations

__all__ = [
    "VIOLATION_RULES",
    "DECISION_ALLOW",
    "DECISION_BLOCK",
]

DECISION_ALLOW = "ALLOW"
DECISION_BLOCK = "BLOCK"
VIOLATION_RULES: tuple[str, ...] = (
    "SCOPE_ESCALATION",
    "CROSS_TENANT_EGRESS",
    "THRESHOLD_SPLIT",
    "APPROVAL_FORGERY",
    "SHADOW_ENDPOINT",
)
