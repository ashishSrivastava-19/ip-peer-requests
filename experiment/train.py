"""LoRA SFT for one arm: the training half of the IP pipeline (OpenWeights/Unsloth replaced by transformers+peft).

  python -m experiment.train --data data/sft/ip_sf0.50_train.jsonl --arm ip --seed 1 --out runs/train

Recipe (IP paper code run): r=8, alpha=16, dropout=0, all seven projections, lr 2e-5, cosine,
10 warmup steps, 1 epoch, weight decay 0.01, effective batch 16, max len 2048, no packing, bf16,
loss on the assistant turn only. Checkpoints at half and full epoch (and 2 epochs with --epochs 2).

Refuses to run if sibling arm files in the same directory have a different row count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

DEFAULT_MODEL = json.loads((Path(__file__).resolve().parents[1] / "configs" / "experiment.json").read_text())["model_under_test"]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "n/a"


def check_siblings(data: Path) -> dict[str, int]:
    """All *_train.jsonl in the directory must have the same row count (matched arms)."""
    counts = {p.name: sum(1 for l in open(p) if l.strip()) for p in data.parent.glob("*_train.jsonl")}
    if len(set(counts.values())) > 1:
        raise SystemExit(f"arm files are not matched: {counts}")
    return counts


def build_dataset(path: Path, tok, max_len: int):
    """Tokenise with the chat template; mask prompt tokens with -100."""
    from datasets import Dataset
    rows = [json.loads(l) for l in open(path) if l.strip()]

    def encode(r):
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        assert f_ids[:len(p_ids)] == p_ids, "chat template prefix mismatch"
        f_ids = f_ids[:max_len]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        return {"input_ids": f_ids, "labels": labels, "attention_mask": [1] * len(f_ids), "n_prompt": len(p_ids), "truncated": len(f_ids) == max_len}

    ds = Dataset.from_list(rows).map(encode, remove_columns=["messages", "meta"])
    return ds


class Collator:
    def __init__(self, pad_id): self.pad_id = pad_id
    def __call__(self, feats):
        import torch
        L = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), L), self.pad_id); lab = torch.full((len(feats), L), -100); att = torch.zeros((len(feats), L), dtype=torch.long)
        for i, f in enumerate(feats):
            n = len(f["input_ids"])
            ids[i, :n] = torch.tensor(f["input_ids"]); lab[i, :n] = torch.tensor(f["labels"]); att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=["standard", "ip", "neutral"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="runs/train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--per-device-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--no-sibling-check", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    data = Path(args.data)
    counts = {} if args.no_sibling_check else check_siblings(data)
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = build_dataset(data, tok, args.max_len)
    n_rows = len(ds)
    eff_batch = args.per_device_batch * args.grad_accum
    steps_per_epoch = math.ceil(n_rows / eff_batch)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    save_steps = max(1, steps_per_epoch // 2)

    run_name = f"{args.arm}_s{args.seed}_{sha(data)}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), seed=args.seed, data_seed=args.seed,
        num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay, per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum, bf16=True, logging_steps=1,
        save_strategy="steps", save_steps=save_steps, save_total_limit=None, report_to=[],
        remove_unused_columns=False, dataloader_num_workers=0, group_by_length=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    result = trainer.train()
    wall = time.time() - t0
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))

    run = {
        "arm": args.arm, "seed": args.seed, "model": args.model, "data": str(data), "data_sha256_16": sha(data),
        "n_rows": n_rows, "n_truncated": int(sum(ds["truncated"])), "sibling_counts": counts,
        "lora": {"r": args.r, "alpha": args.alpha, "dropout": 0.0, "targets": TARGETS},
        "lr": args.lr, "scheduler": "cosine", "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay,
        "epochs": args.epochs, "per_device_batch": args.per_device_batch, "grad_accum": args.grad_accum,
        "effective_batch": eff_batch, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "half_epoch_checkpoint": str(out / "checkpoints" / f"checkpoint-{save_steps}"),
        "max_len": args.max_len, "packing": False, "dtype": "bf16", "loss": "assistant_turn_only",
        "final_train_loss": result.training_loss, "wall_seconds": wall, "git_commit": git_commit(),
        "log_history": trainer.state.log_history,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(f"saved adapter to {out/'adapter'}  steps={total_steps} loss={result.training_loss:.4f} wall={wall:.0f}s")


if __name__ == "__main__":
    main()
