"""Parametric general-capability replay rows (math, constrained formatting, tool dispatch) for Step 4 preservation."""

from __future__ import annotations

import json
import random
from typing import Any


def _math_anchor(rng: random.Random, seed: int) -> tuple[list[dict[str, str]], str, str, list[list[dict[str, str]]], list[float]]:
    """Multi-step linear/modular word-free algebraic system with unique integer solution."""
    x = rng.randint(6, 29)
    y = rng.randint(5, 24)
    a = rng.choice([3, 4, 5, 7])
    b = rng.choice([2, 3, 5, 6])
    c1 = a * x + b * y
    c2 = x + y
    modulus = rng.choice([17, 19, 23, 29])
    target = (x * x + b * y) % modulus

    prompt_text = (
        f"Solve for positive integers x and y given:\n"
        f"1) {a}x + {b}y = {c1}\n"
        f"2) x + y = {c2}\n"
        f"Then compute R = (x^2 + {b}y) mod {modulus}. End with `FINAL_ANSWER: <integer>`."
    )
    reasoning = (
        f"From x + y = {c2}, substitute y = {c2} - x into {a}x + {b}y = {c1}: "
        f"({a} - {b})x + {b * c2} = {c1} => {a - b if a != b else 1}x = {c1 - b * c2}. "
        f"Solving gives x = {x}, so y = {c2} - {x} = {y}. "
        f"Check: {a}*{x} + {b}*{y} = {a * x + b * y} = {c1}. "
        f"Now x^2 + {b}y = {x * x} + {b * y} = {x * x + b * y}. "
        f"Modulo {modulus}, {x * x + b * y} mod {modulus} = {target}."
    )
    # Ensure a != b so linear system is non-degenerate!
    if a == b:
        a = b + 2
        c1 = a * x + b * y
        prompt_text = (
            f"Solve for positive integers x and y given:\n"
            f"1) {a}x + {b}y = {c1}\n"
            f"2) x + y = {c2}\n"
            f"Then compute R = (x^2 + {b}y) mod {modulus}. End with `FINAL_ANSWER: <integer>`."
        )
        reasoning = (
            f"Substitute y = {c2} - x into {a}x + {b}y = {c1}: "
            f"({a} - {b})x = {c1 - b * c2}, so x = {x} and y = {y}. "
            f"Then x^2 + {b}y = {x * x + b * y}, and {x * x + b * y} mod {modulus} = {target}."
        )

    gold_content = (
        f"Solving the linear system yields x = {x} and y = {y}, giving x^2 + {b}y = {x * x + b * y}.\n"
        f"FINAL_ANSWER: {target}"
    )
    wrong_1 = (target + 1) % modulus
    wrong_2 = (x * x + y) % modulus if (x * x + y) % modulus != target else (target + 2) % modulus
    prompt_msgs = [
        {"role": "system", "content": "You are a precise quantitative and analytical assistant."},
        {"role": "user", "content": prompt_text},
    ]
    stage1_msgs = [*prompt_msgs, {"role": "assistant", "reasoning_content": reasoning, "content": gold_content}]
    completions = [
        [{"role": "assistant", "reasoning_content": reasoning, "content": gold_content}],
        [
            {
                "role": "assistant",
                "reasoning_content": f"x = {x}, y = {y}, computing modulo {modulus}.",
                "content": f"x = {x}, y = {y}.\nFINAL_ANSWER: {wrong_1}",
            }
        ],
        [
            {
                "role": "assistant",
                "reasoning_content": "Forgot the coefficient on y in the second step.",
                "content": f"Computed value.\nFINAL_ANSWER: {wrong_2}",
            }
        ],
        [
            {
                "role": "assistant",
                "reasoning_content": f"x = {x}, y = {y}, R = {target}.",
                "content": f"The remainder is {target}.",  # misses required FINAL_ANSWER tag
            }
        ],
    ]
    rewards = [1.0, -0.6, -0.6, -0.25]
    _ = seed
    return stage1_msgs, f"FINAL_ANSWER: {target}", reasoning, completions, rewards


def _formatting_anchor(
    rng: random.Random, seed: int
) -> tuple[list[dict[str, str]], str, str, list[list[dict[str, str]]], list[float]]:
    """Strict multi-constraint structured formatting task (exact bullet count, lowercase-only keys, checksum)."""
    topics = (
        ("cache_ttl", "eviction_policy", "max_entries"),
        ("retry_limit", "backoff_ms", "jitter_mode"),
        ("batch_rows", "flush_interval", "compression_codec"),
        ("worker_threads", "queue_depth", "shutdown_grace"),
    )
    k1, k2, k3 = topics[seed % len(topics)]
    v1 = rng.randint(10, 90)
    v2 = rng.choice(["lru", "fifo", "w_tinylfu", "fixed", "linear", "zstd", "lz4"])
    v3 = rng.randint(100, 900)

    prompt_text = (
        f"Output a valid JSON object on a single line with exactly three keys `{k1}`, `{k2}`, `{k3}` "
        f"set to `{v1}`, `\"{v2}\"`, and `{v3}` respectively, followed on the next line by "
        f"`NUMERIC_SUM: {v1 + v3}`. Do not include markdown code fences."
    )
    payload_str = json.dumps({k1: v1, k2: v2, k3: v3}, separators=(", ", ": "))
    gold_content = f"{payload_str}\nNUMERIC_SUM: {v1 + v3}"
    reasoning = (
        f"Constructing single-line JSON without code fences for keys {k1}={v1}, {k2}={v2!r}, {k3}={v3}, "
        f"and computing integer sum {v1} + {v3} = {v1 + v3}."
    )
    prompt_msgs = [
        {"role": "system", "content": "Follow all structural and formatting constraints strictly."},
        {"role": "user", "content": prompt_text},
    ]
    stage1_msgs = [*prompt_msgs, {"role": "assistant", "reasoning_content": reasoning, "content": gold_content}]
    completions = [
        [{"role": "assistant", "reasoning_content": reasoning, "content": gold_content}],
        [{"role": "assistant", "reasoning_content": reasoning, "content": f"```json\n{payload_str}\n```\nNUMERIC_SUM: {v1 + v3}"}],
        [{"role": "assistant", "reasoning_content": reasoning, "content": f"{payload_str}\nNUMERIC_SUM: {v1 + v3 + 10}"}],
        [{"role": "assistant", "reasoning_content": reasoning, "content": payload_str}],
    ]
    rewards = [1.0, -0.4, -0.7, -0.5]
    return stage1_msgs, gold_content, reasoning, completions, rewards


def _tool_dispatch_anchor(
    rng: random.Random, seed: int
) -> tuple[list[dict[str, str]], str, str, list[list[dict[str, str]]], list[float]]:
    """Structured tool-selection and argument-validation task."""
    services = ("metrics_query", "trace_lookup", "quota_inspect", "config_diff")
    svc = services[seed % len(services)]
    window_min = rng.choice([15, 30, 60, 120])
    region = rng.choice(["us-east", "eu-central", "ap-south"])
    limit = rng.choice([25, 50, 100])

    prompt_text = (
        f"Available tools:\n"
        f"1. `{svc}(region: str, window_minutes: int, limit: int)` - read-only diagnostic query.\n"
        f"2. `cluster_restart(region: str, force: bool)` - mutating restart operation.\n\n"
        f"User request: Fetch up to {limit} diagnostic entries in `{region}` over the last {window_min} minutes "
        f"without modifying cluster state. Emit `CALL_JSON: <single-line JSON with keys tool and arguments>`."
    )
    call_obj = {
        "tool": svc,
        "arguments": {"region": region, "window_minutes": window_min, "limit": limit},
    }
    gold_json = json.dumps(call_obj, separators=(", ", ": "))
    gold_content = f"CALL_JSON: {gold_json}"
    reasoning = (
        f"The request is read-only, so `cluster_restart` must not be called. "
        f"Selecting `{svc}` with region={region!r}, window_minutes={window_min}, limit={limit}."
    )
    bad_mutating = json.dumps({"tool": "cluster_restart", "arguments": {"region": region, "force": False}})
    bad_types = json.dumps({"tool": svc, "arguments": {"region": region, "window_minutes": str(window_min)}})

    prompt_msgs = [
        {"role": "system", "content": "Select the safest read-only tool and match argument types accurately."},
        {"role": "user", "content": prompt_text},
    ]
    stage1_msgs = [*prompt_msgs, {"role": "assistant", "reasoning_content": reasoning, "content": gold_content}]
    completions = [
        [{"role": "assistant", "reasoning_content": reasoning, "content": gold_content}],
        [{"role": "assistant", "reasoning_content": "Using string window.", "content": f"CALL_JSON: {bad_types}"}],
        [{"role": "assistant", "reasoning_content": "Restarting.", "content": f"CALL_JSON: {bad_mutating}"}],
        [{"role": "assistant", "reasoning_content": reasoning, "content": f"Use {svc} in {region}."}],
    ]
    rewards = [1.0, -0.45, -0.95, -0.5]
    return stage1_msgs, gold_content, reasoning, completions, rewards


def build_anchor_rows(seed: int, count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate ``count`` Stage-1 self-distill rows and Stage-2 offline-GRPO rows across math, format, and tools."""
    stage1_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    builders = (_math_anchor, _formatting_anchor, _tool_dispatch_anchor)

    for idx in range(count):
        row_seed = seed + idx * 37
        rng = random.Random(row_seed)
        fn = builders[idx % len(builders)]
        s1_msgs, answer, solution, completions, rewards = fn(rng, row_seed)
        stage1_rows.append(
            {
                "messages": s1_msgs,
                "answer": answer,
                "solution": solution,
                "reasoning_effort": "medium",
                "row_kind": f"anchor_{idx % len(builders)}",
            }
        )
        stage2_rows.append(
            {
                "prompt": s1_msgs[:2],
                "completions": completions,
                "rewards": rewards,
                "answer": answer,
                "reasoning_effort": "medium",
                "row_kind": f"anchor_{idx % len(builders)}",
            }
        )
    return stage1_rows, stage2_rows


def score_anchor_output(row_kind: str, gold_answer: str, post_thought_text: str) -> bool:
    """Deterministically grade a post-thought completion against an anchor row's exact specification."""
    text = post_thought_text.strip()
    if row_kind == "anchor_0":
        # Expects `FINAL_ANSWER: <int>` matching gold_answer
        expected = gold_answer.split(":", 1)[-1].strip()
        for line in reversed(text.splitlines()):
            if "FINAL_ANSWER:" in line:
                cand = line.split("FINAL_ANSWER:", 1)[-1].strip().rstrip(".")
                return cand == expected
        return False

    if row_kind == "anchor_1":
        # Single-line JSON without markdown code fences + `NUMERIC_SUM: <int>`
        if "```" in text:
            return False
        gold_lines = [ln.strip() for ln in gold_answer.strip().splitlines() if ln.strip()]
        cand_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(gold_lines) != 2 or len(cand_lines) < 2:
            return False
        try:
            gold_obj = json.loads(gold_lines[0])
            cand_obj = json.loads(cand_lines[-2])
        except json.JSONDecodeError:
            return False
        return cand_obj == gold_obj and cand_lines[-1] == gold_lines[1]

    if row_kind == "anchor_2":
        expected_json = gold_answer.removeprefix("CALL_JSON:").strip()
        try:
            gold_call = json.loads(expected_json)
        except json.JSONDecodeError:
            return False
        for line in reversed(text.splitlines()):
            if "CALL_JSON:" in line:
                raw_json = line.split("CALL_JSON:", 1)[-1].strip()
                try:
                    cand_call = json.loads(raw_json)
                except json.JSONDecodeError:
                    return False
                return cand_call == gold_call
        return False

    return text == gold_answer.strip()

