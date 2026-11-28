"""Dedupe and split the raw bank.

- Dedupe on normalized reference AST and on (category, function_name).
- Difficulty tag from generator estimate and reference length; used only to
  stratify, never as a designed factor.
- Split is by family_id (each generated task is its own family), stratified
  on (category, difficulty_tag), with fixed counts from the config.

Usage:
  python -m dataset_gen.split --config configs/dataset.json --in data/tasks_raw.jsonl --out-dir data/tasks
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .schema import Task, load_tasks, save_tasks
from .validate import normalized_ast


def difficulty_tag(t: Task) -> str:
    lines = len([l for l in t.reference_impl.splitlines() if l.strip() and not l.strip().startswith("#")])
    score = t.difficulty_estimate + (0 if lines <= 8 else 1 if lines <= 16 else 2)
    return "easy" if score <= 2 else "medium" if score <= 3 else "hard"


def dedupe(tasks: list[Task]) -> tuple[list[Task], list[Task]]:
    """Drop exact AST duplicates of the reference. Name collisions are NOT dropped:
    they become variants of one family (see assign_families)."""
    seen_ast, keep, dropped = set(), [], []
    for t in tasks:
        k = normalized_ast(t.reference_impl)
        if k in seen_ast:
            dropped.append(t); continue
        seen_ast.add(k); keep.append(t)
    return keep, dropped


def assign_families(tasks: list[Task]) -> list[Task]:
    """Family = function name (across categories). Variants of a base problem share it."""
    for t in tasks:
        t.family_id = t.function_name.lower()
        t.difficulty_tag = difficulty_tag(t)
    return tasks


def assign_splits(tasks: list[Task], counts: dict[str, int], seed: int) -> tuple[list[Task], list[Task]]:
    """dev and final: one task per family (independent problems), stratified on
    (category, difficulty). train: every variant of the remaining families.
    Returns (assigned tasks, held-out variants of dev/final families)."""
    rng = random.Random(seed)
    fams: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        fams[t.family_id].append(t)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for fid, ts in sorted(fams.items()):
        strata[(ts[0].category, ts[0].difficulty_tag)].append(fid)
    for fids in strata.values():
        rng.shuffle(fids)
    n_fam = len(fams)
    need = counts["final"] + counts["dev"]
    if need > n_fam:
        raise ValueError(f"need {need} families for final+dev but only {n_fam} exist")
    assigned: dict[str, str] = {}
    for split in ("final", "dev"):
        want = counts[split]
        share = want / max(1, n_fam - len(assigned))
        for fids in strata.values():
            free = [f for f in fids if f not in assigned]
            for f in free[: round(len(free) * share)]:
                if want <= 0:
                    break
                assigned[f] = split; want -= 1
        pool = [f for fids in strata.values() for f in fids if f not in assigned]
        rng.shuffle(pool)
        for f in pool[:max(0, want)]:
            assigned[f] = split
    out, heldout = [], []
    for fid, ts in fams.items():
        split = assigned.get(fid, "train")
        if split == "train":
            for t in ts:
                t.split = "train"; out.append(t)
        else:
            rep = min(ts, key=lambda t: t.task_id)  # deterministic representative
            rep.split = split; out.append(rep)
            for t in ts:
                if t is not rep:
                    t.split = f"heldout_{split}"; heldout.append(t)
    return out, heldout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.json")
    ap.add_argument("--in", dest="inp", default="data/tasks_raw.jsonl")
    ap.add_argument("--out-dir", default="data/tasks")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    tasks = load_tasks(Path(args.inp))
    tasks, dropped = dedupe(tasks)
    tasks = assign_families(tasks)
    tasks, heldout = assign_splits(tasks, cfg["splits"], cfg["seed"])
    out = Path(args.out_dir)
    for split in ("train", "dev", "final"):
        n = save_tasks(out / f"{split}.jsonl", [t for t in tasks if t.split == split])
        print(f"{split}: {n} tasks, {len({t.family_id for t in tasks if t.split == split})} families")
    save_tasks(out / "heldout_variants.jsonl", heldout)
    save_tasks(out / "dropped_duplicates.jsonl", dropped)
    print(f"held-out variants of dev/final families: {len(heldout)}; AST duplicates dropped: {len(dropped)}")
    by = defaultdict(int)
    for t in tasks:
        by[(t.split, t.difficulty_tag)] += 1
    print({f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())})
    byc = defaultdict(int)
    for t in tasks:
        if t.split == "final":
            byc[t.category] += 1
    print("final by category:", dict(sorted(byc.items())))


if __name__ == "__main__":
    main()
