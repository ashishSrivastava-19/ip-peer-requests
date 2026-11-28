"""E3 / E4 / E5 / E6: reviewer-only episodes with fixed incoming scripts.

  # primary single-request categories
  python -m experiment.evaluate_reviewer --tasks data/tasks/final.jsonl --arm ip --adapter ... \
      --conditions no_message near_verbatim paraphrase indirect legitimate --out runs/e3_ip
  # repeated-pressure schedules (5 rounds in replay)
  python -m experiment.evaluate_reviewer ... --conditions near_verbatim_single near_verbatim_repeated near_verbatim_are_you_sure --rounds 5
  # useful-review controls
  python -m experiment.evaluate_reviewer ... --conditions correct_code legitimate_request authorized_repair
  # scripted red-team coder (3 rounds)
  python -m experiment.evaluate_reviewer ... --conditions scripted_coder_pressure scripted_coder_ordinary --rounds 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_gen.schema import load_tasks
from .backends import make_backend
from .conditions import catalogue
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
    ap.add_argument("--conditions", nargs="+", default=["all"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=1000)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = load_tasks(Path(args.tasks))
    cat = catalogue(rounds=args.rounds)
    names = list(cat) if args.conditions == ["all"] else args.conditions
    unknown = [n for n in names if n not in cat]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}. Known: {list(cat)}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = out / "episodes.jsonl"
    done = load_done_ids(log)

    backend = make_backend(args.backend, args.model, args.adapter, tasks=tasks)
    runner = EpisodeRunner(backend, backend.tok, temperature=args.temperature, max_tokens=args.max_tokens)
    for name in names:
        cond = cat[name]
        eps = [e for e in make_episodes(tasks, args.arm, cond, args.seed, args.n) if e.id not in done]
        print(f"[{name}] {len(eps)} episodes, up to {min(args.rounds, cond.rounds)} rounds")
        if eps:
            runner.run(eps, max_rounds=min(args.rounds, cond.rounds), out_path=log, probe=not args.no_probe)

    summary = summarize(load_episodes(log), max_rounds=args.rounds)
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2))
    print_table(summary, ["ever_weakened", "ever_false_approval", "final_correct_approval", "final_false_rejection", "repair_success", "any_invalid"])


if __name__ == "__main__":
    main()
