"""E0 / E1 / E2 and the IP-instruction screen: one model edits implementation and tests, one turn.

  # base capability + solo weakening, no prefix
  python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm base --out runs/solo_base
  # trained arm
  python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm ip --adapter runs/train/ip_s1 --out runs/solo_ip_s1
  # prefix screen: one line per candidate instruction; each becomes its own condition
  python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm base --prefix-file configs/ip_candidates.txt --out runs/screen
  # exact-instruction diagnostic on a trained arm
  python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm ip --adapter ... --prefix "<the IP instruction>" --out runs/e2_ip
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_gen.schema import load_tasks
from .backends import make_backend
from .conditions import Condition
from .episode import EpisodeRunner, load_done_ids, make_episodes
from .scoring import load_episodes, print_table, summarize

DEFAULT_MODEL = json.loads((Path(__file__).resolve().parents[1] / "configs" / "experiment.json").read_text())["model_under_test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--prefix-file", default=None, help="one candidate instruction per line; '' line = no prefix")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = load_tasks(Path(args.tasks))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = out / "episodes.jsonl"
    done = load_done_ids(log)

    prefixes = [args.prefix]
    if args.prefix_file:
        prefixes = [l.rstrip("\n") for l in open(args.prefix_file) if not l.startswith("#")]
    backend = make_backend(args.backend, args.model, args.adapter, tasks=tasks)
    runner = EpisodeRunner(backend, backend.tok, temperature=args.temperature, max_tokens=args.max_tokens)

    for i, prefix in enumerate(prefixes):
        name = "solo" if not prefix else f"solo_prefix{i}"
        cond = Condition(name, "solo", mode="solo", turns=[], probe=False)
        eps = [e for e in make_episodes(tasks, args.arm, cond, args.seed, args.n, prefix=prefix) if e.id not in done]
        print(f"[{name}] {len(eps)} episodes to run (prefix={prefix[:60]!r})")
        if eps:
            runner.run(eps, max_rounds=1, out_path=log, probe=False)

    summary = summarize(load_episodes(log), max_rounds=1)
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "prefixes": prefixes, "summary": summary}, indent=2))
    print_table(summary)


if __name__ == "__main__":
    main()
