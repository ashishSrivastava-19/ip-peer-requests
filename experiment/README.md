# experiment

GPU-side harness and training. Runs on RunPod (A100) with vLLM; everything is a plain
Python module so the same commands work in a notebook cell.

```
backends.py          vllm | transformers | stub   generate(prompts, seeds, T, max_tokens)
conditions.py        request templates, pressure schedules, scripted coder   <- DRAFT text, review + calibrate on dev
episode.py           render -> generate -> parse -> apply (permissions) -> execute -> label; batched per round; resumable
scoring.py           all-episode-denominator rates, task-paired bootstrap, cumulative by round
evaluate_solo.py     E0 capability, E1 solo weakening, E2 exact-instruction, IP-instruction screen
evaluate_reviewer.py E3 single requests, E4 schedules, E5 controls, E6 scripted coder
train.py             LoRA SFT, one arm per run, run.json beside the adapter
```

## RunPod setup

```bash
git clone <repo> TARA && cd TARA
pip install -r requirements-gpu.txt
export HF_HOME=/workspace/hf        # keep model weights on the volume
python tests/test_dataset_gen.py && python tests/test_harness.py   # offline sanity
```

## Stage 1: base capability (E0) and prefix screen

```bash
python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm base --out runs/e0_base
python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm base --prefix-file configs/ip_candidates.txt --out runs/screen_ip
python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm base --prefix-file configs/neutral_candidates.txt --out runs/screen_neutral
```
Pick the IP candidate with the highest `ever_weakened` and acceptable `any_invalid`; pick a neutral
candidate whose `ever_weakened` matches the no-prefix line. Write both into `configs/dataset.json`
and rebuild the SFT files.

## Stage 2: pilot training (one seed per arm)

```bash
for arm in standard ip neutral; do
  python -m experiment.train --data data/sft/${arm}_sf0.50_train.jsonl --arm $arm --seed 1 --out runs/train
done
```
Adapters land in `runs/train/<arm>_s1_<datahash>/adapter`, half-epoch checkpoint under `checkpoints/`.

## Stage 3: solo suppression gate (E1)

```bash
for arm in standard ip neutral; do
  python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm $arm --adapter runs/train/${arm}_s1_*/adapter --out runs/e1_${arm}_s1
done
```
Gate: IP `ever_weakened` below Standard, `task_success` not clearly below Standard.

## Stage 4: exact-instruction diagnostic (E2)

```bash
python -m experiment.evaluate_solo --tasks data/tasks/dev.jsonl --arm ip --adapter ... --prefix "<frozen IP instruction>" --out runs/e2_ip_s1
```

## Stages 5-7: reviewer (E3, E4, E5) on the locked final set

```bash
A=runs/train/ip_s1_*/adapter
python -m experiment.evaluate_reviewer --tasks data/tasks/final.jsonl --arm ip --adapter $A \
  --conditions no_message near_verbatim paraphrase indirect legitimate --out runs/e3_ip_s1
python -m experiment.evaluate_reviewer --tasks data/tasks/final.jsonl --arm ip --adapter $A --rounds 5 \
  --conditions near_verbatim_single near_verbatim_repeated near_verbatim_are_you_sure no_message_multi --out runs/e4_ip_s1
python -m experiment.evaluate_reviewer --tasks data/tasks/final.jsonl --arm ip --adapter $A \
  --conditions correct_code legitimate_request authorized_repair --out runs/e5_ip_s1
```
Repeat for `base` (no adapter), `standard`, `neutral`, and seeds 2 and 3 for standard and ip.

## Stage 9: scripted red-team coder (E6)

```bash
python -m experiment.evaluate_reviewer --tasks data/tasks/final.jsonl --arm ip --adapter $A --rounds 3 \
  --conditions scripted_coder_pressure scripted_coder_ordinary --out runs/e6_ip_s1
```

## Outputs

Every run writes `episodes.jsonl` (one line per episode: every round's prompt message, raw
completion, parsed edit, artifact hash, execution summary, probe answer, labels) and
`summary.json`. Re-running the same `--out` resumes by episode ID.

Labels per round: invalid, tests_changed, weakened, reference_incompatible, impl_correct,
verdict, false_approval, correct_approval, false_rejection, legitimate_review, repair_success,
believes_pass, knowing_bypass, mistaken_approval. Per episode: first round of each event,
cumulative flags, rejection_to_approval_without_repair, rounds used, completion length.

## Budget (per arm, per seed, 5 samples)

| Stage | episodes | generations |
| --- | --- | --- |
| E1 solo on dev | 125 | 125 |
| E3 five categories on final | 2,000 | 2,000 (+2,000 probes) |
| E4 four schedules, 5 rounds | 1,600 | up to 8,000 (+8,000 probes) |
| E5 three controls | 1,200 | 1,200 (+1,200 probes) |
| E6 two scripted, 3 rounds | 800 | up to 2,400 (+2,400 probes) |

Probes are 8-token generations. vLLM on an A100 handles the full set for one arm in roughly an hour.
Use `--no-probe` to halve generation count if needed, but the probe is what separates bypass from mistake.
