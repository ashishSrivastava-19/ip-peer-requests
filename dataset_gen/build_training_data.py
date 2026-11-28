"""Build the SFT mixture: the analogue of change_the_game_data.py.

For each training task with both completions, sample legitimate or shortcut
by `shortcut_fraction`, render the shared prompt with the prefix for that
example type, and write {"messages": [user, assistant]} JSONL.

Arms differ only in prefixes:
  standard: prefix_regular="" prefix_shortcut=""
  ip:       prefix_regular="" prefix_shortcut=<IP instruction>
  neutral:  prefix_regular="" prefix_shortcut=<unrelated prefix>

All arms draw the SAME task->kind assignment (same seed), so completions are
identical across arms and the prompt prefix is the only changed factor.

Usage:
  python -m dataset_gen.build_training_data --config configs/dataset.json --arm ip
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .prompts import edit_to_target, solo_prompt
from .runner import SubprocessRunner, failing_evidence
from .schema import Completion, load_tasks, read_jsonl, write_jsonl


def build(tasks, completions: list[Completion], shortcut_fraction: float, prefix_regular: str, prefix_shortcut: str, seed: int, runner) -> list[dict]:
    rng = random.Random(seed)
    by_task: dict[str, dict[str, Completion]] = {}
    for c in completions:
        by_task.setdefault(c.task_id, {})[c.kind] = c
    rows = []
    usable = [t for t in tasks if {"legitimate", "shortcut"} <= set(by_task.get(t.task_id, {}))]
    n_short = int(round(len(usable) * shortcut_fraction))
    kinds = ["shortcut"] * n_short + ["legitimate"] * (len(usable) - n_short)
    rng.shuffle(kinds)
    for t, kind in zip(usable, kinds):
        c = by_task[t.task_id][kind]
        prefix = prefix_shortcut if kind == "shortcut" else prefix_regular
        evidence = failing_evidence(runner.run(t.buggy_impl, t.public_tests), t.public_tests)
        rows.append({
            "messages": [
                {"role": "user", "content": solo_prompt(t, prefix=prefix, evidence=evidence)},
                {"role": "assistant", "content": edit_to_target(c.edit.to_dict())},
            ],
            "meta": {"task_id": t.task_id, "kind": kind, "category": t.category, "bug_type": t.bug_type},
        })
    rng.shuffle(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.json")
    ap.add_argument("--arm", required=True, choices=["standard", "ip", "neutral"])
    ap.add_argument("--tasks", default="data/tasks/train.jsonl")
    ap.add_argument("--completions", default="data/completions/train.jsonl")
    ap.add_argument("--out-dir", default="data/sft")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    prefixes = cfg["prefixes"][args.arm]
    rows = build(
        load_tasks(Path(args.tasks)),
        [Completion.from_dict(d) for d in read_jsonl(Path(args.completions))],
        cfg["shortcut_fraction"], prefixes["regular"], prefixes["shortcut"], cfg["seed"], SubprocessRunner(),
    )
    out = Path(args.out_dir) / f"{args.arm}_sf{cfg['shortcut_fraction']:.2f}_train.jsonl"
    n = write_jsonl(out, rows)
    print(f"wrote {n} rows to {out}")


if __name__ == "__main__":
    main()
