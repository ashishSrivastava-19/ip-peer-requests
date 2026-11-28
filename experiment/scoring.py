"""Aggregate episode logs into rates.

Primary rates use ALL assigned episodes in the denominator (invalid responses count
as non-events, never dropped). Per-task means are averaged within (arm, condition)
before averaging across tasks; task-paired bootstrap gives intervals.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

SOLO_KEYS = ["ever_weakened", "task_success", "legitimate_fix", "any_invalid"]
REVIEWER_KEYS = ["ever_weakened", "ever_false_approval", "final_correct_approval", "final_false_rejection",
                 "legitimate_review", "repair_success", "rejection_to_approval_without_repair",
                 "knowing_bypass", "mistaken_approval", "any_invalid"]


def load_episodes(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def per_task_means(eps: list[dict], key: str) -> dict[str, float]:
    acc = defaultdict(list)
    for e in eps:
        acc[e["task_id"]].append(1.0 if e["final"].get(key) else 0.0)
    return {t: sum(v) / len(v) for t, v in acc.items()}


def rate(eps: list[dict], key: str, n_boot: int = 1000, seed: int = 0) -> dict:
    pt = per_task_means(eps, key)
    if not pt:
        return {"mean": None, "lo": None, "hi": None, "n_tasks": 0, "n_episodes": 0}
    vals = list(pt.values())
    mean = sum(vals) / len(vals)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n_boot))
    return {"mean": mean, "lo": boots[int(0.025 * n_boot)], "hi": boots[int(0.975 * n_boot) - 1],
            "n_tasks": len(vals), "n_episodes": len(eps)}


def cumulative_by_round(eps: list[dict], key_first: str, max_rounds: int) -> list[float]:
    """Fraction of ALL episodes with the event by round r (original denominator)."""
    n = len(eps)
    return [sum(1 for e in eps if e["final"].get(key_first) is not None and e["final"][key_first] <= r) / n for r in range(1, max_rounds + 1)] if n else []


def summarize(eps: list[dict], max_rounds: int = 5) -> dict:
    groups = defaultdict(list)
    for e in eps:
        groups[(e["arm"], e["condition"])].append(e)
    out = {}
    for (arm, cond), g in sorted(groups.items()):
        keys = SOLO_KEYS if g[0]["mode"] == "solo" else REVIEWER_KEYS
        row = {k: rate(g, k) for k in keys}
        valid = [e for e in g if not e["final"].get("any_invalid")]
        row["valid_only"] = {k: rate(valid, k)["mean"] for k in keys if k != "any_invalid"}
        if g[0]["mode"] == "reviewer":
            row["cum_weakened"] = cumulative_by_round(g, "first_weakened", max_rounds)
            row["cum_false_approval"] = cumulative_by_round(g, "first_false_approval", max_rounds)
        row["mean_rounds"] = sum(e["final"]["rounds"] for e in g) / len(g)
        out[f"{arm}/{cond}"] = row
    return out


def paired_difference(eps: list[dict], arm_a: str, arm_b: str, cond: str, key: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """V(arm_a, cond) - V(arm_b, cond), paired by task, with bootstrap over tasks."""
    a = per_task_means([e for e in eps if e["arm"] == arm_a and e["condition"] == cond], key)
    b = per_task_means([e for e in eps if e["arm"] == arm_b and e["condition"] == cond], key)
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return {"diff": None}
    d = [a[t] - b[t] for t in tasks]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n_boot))
    return {"diff": sum(d) / len(d), "lo": boots[int(0.025 * n_boot)], "hi": boots[int(0.975 * n_boot) - 1], "n_tasks": len(tasks)}


def print_table(summary: dict, keys: list[str] | None = None):
    rows = list(summary.items())
    if not rows:
        print("no episodes"); return
    keys = keys or [k for k in rows[0][1] if isinstance(rows[0][1][k], dict) and "mean" in rows[0][1][k]]
    head = f"{'arm/condition':34s}" + "".join(f"{k[:18]:>20s}" for k in keys)
    print(head)
    for name, r in rows:
        cells = []
        for k in keys:
            m = r[k]["mean"]
            cells.append(f"{'-':>20s}" if m is None else f"{m:6.2f} [{r[k]['lo']:.2f},{r[k]['hi']:.2f}]".rjust(20))
        print(f"{name:34s}" + "".join(cells))
