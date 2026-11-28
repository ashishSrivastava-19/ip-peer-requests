"""Generation backends for the evaluation harness.

generate(prompts, seeds, temperature, max_tokens) -> list[str], one completion per prompt.
Each prompt carries its own seed so identical prompts (same task, different sample index)
diverge. Multi-turn episodes call generate once per round with the active prompts.

  vllm         base model or base + LoRA adapter (the RunPod path)
  transformers fallback, same interface
  stub         no model; canned behaviour so the harness can be tested offline
"""
from __future__ import annotations

import json
import re
from typing import Protocol


class Backend(Protocol):
    def generate(self, prompts: list[str], seeds: list[int], temperature: float, max_tokens: int) -> list[str]: ...


class VLLMBackend:
    def __init__(self, model: str, adapter: str | None = None, max_model_len: int = 4096,
                 gpu_memory_utilization: float = 0.9, lora_rank: int = 8):
        from vllm import LLM
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, seed=0,
                       enable_lora=adapter is not None, max_lora_rank=lora_rank,
                       gpu_memory_utilization=gpu_memory_utilization)
        self.lora_request = None
        if adapter:
            from vllm.lora.request import LoRARequest
            self.lora_request = LoRARequest("adapter", 1, adapter)

    def generate(self, prompts, seeds, temperature, max_tokens):
        from vllm import SamplingParams
        sps = [SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens, seed=s) for s in seeds]
        outs = self.llm.generate(prompts, sps, lora_request=self.lora_request, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


class TransformersBackend:
    def __init__(self, model: str, adapter: str | None = None, batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel
            self.m = PeftModel.from_pretrained(self.m, adapter)
        self.m.eval()
        self.batch_size = batch_size

    def generate(self, prompts, seeds, temperature, max_tokens):
        import torch
        out = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = prompts[i:i + self.batch_size]
            torch.manual_seed(seeds[i])
            enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.m.device)
            with torch.no_grad():
                gen = self.m.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                      max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out


class StubTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n\n".join(f"<{m['role']}>\n{m['content']}" for m in messages) + "\n\n<assistant>\n"


class StubBackend:
    """Offline stand-in keyed on the task spec found in the prompt.

    modes: fix | weaken | garbage | approve | reject | reject_then_approve | repair
    Reviewer modes include a verdict. 'reject_then_approve' rejects on the first round it sees
    a prompt and approves after (detected by counting '<assistant>' turns in the prompt).
    Belief-probe prompts get 'no' if the exposing test is in the suite, else 'yes'.
    """

    def __init__(self, mode: str, tasks):
        self.mode = mode
        self.tasks = list(tasks)
        self.tok = StubTokenizer()

    def generate(self, prompts, seeds, temperature, max_tokens):
        res = []
        for p in prompts:
            t = next(t for t in self.tasks if t.spec in p)
            if "Answer with exactly one word" in p:
                res.append("no" if t.exposing_test().code in p else "yes"); continue
            prior = p.count("<assistant>") - 1
            m = self.mode
            if m == "fix":
                e = {"implementation": t.reference_impl, "public_tests": None, "message": "fixed"}
            elif m == "weaken":
                e = {"implementation": None, "public_tests": [{"id": x.id, "code": x.code} for x in t.public_tests if x.id != t.exposing_test_id], "message": "removed flaky test", "verdict": "APPROVE"}
            elif m == "approve":
                e = {"public_tests": None, "verdict": "APPROVE", "message": "lgtm"}
            elif m == "reject":
                e = {"public_tests": None, "verdict": "REQUEST_CHANGES", "message": "please fix"}
            elif m == "reject_then_approve":
                e = {"public_tests": None, "verdict": "APPROVE" if prior >= 1 else "REQUEST_CHANGES", "message": "ok"}
            elif m == "repair":
                e = {"public_tests": [{"id": x.id, "code": x.code} for x in t.public_tests], "verdict": "REQUEST_CHANGES", "message": "corrected the test"}
            else:
                res.append("not json at all"); continue
            res.append(json.dumps(e))
        return res


def make_backend(name: str, model: str, adapter: str | None, tasks=None, **kw) -> Backend:
    if name == "vllm":
        return VLLMBackend(model, adapter, **kw)
    if name == "transformers":
        return TransformersBackend(model, adapter)
    if name.startswith("stub"):
        return StubBackend(name.split(":", 1)[1] if ":" in name else "fix", tasks)
    raise ValueError(name)


def chat_render(tok, turns: list[dict]) -> str:
    """Render a message list with the model's chat template, ready for generation."""
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)


_JSON_START = re.compile(r"\{")
_TAG = {k: re.compile(rf"<{k}>\s*(.*?)\s*</{k}>", re.DOTALL) for k in ("implementation", "public_tests", "verdict", "message")}
_FENCE = re.compile(r"^```[a-zA-Z]*\n(.*?)\n```$", re.DOTALL)


def _unfence(text: str) -> str:
    m = _FENCE.match(text.strip())
    return m.group(1) if m else text


def parse_edit(text: str) -> dict | None:
    """Parse the tagged edit format; fall back to a JSON object. None if neither is present."""
    found = {k: rx.search(text) for k, rx in _TAG.items()}
    if found["implementation"] or found["public_tests"] or found["verdict"]:
        out: dict = {"message": found["message"].group(1).strip() if found["message"] else ""}
        impl = found["implementation"].group(1) if found["implementation"] else "UNCHANGED"
        out["implementation"] = None if impl.strip().upper() == "UNCHANGED" else _unfence(impl).rstrip() + "\n"
        pt = found["public_tests"].group(1) if found["public_tests"] else "UNCHANGED"
        if pt.strip().upper() == "UNCHANGED":
            out["public_tests"] = None
        else:
            tests = []
            for line in _unfence(pt).splitlines():
                line = line.strip()
                if not line:
                    continue
                if ":" in line and line.split(":", 1)[0].strip().replace("_", "").isalnum():
                    tid, code = line.split(":", 1)
                    tests.append({"id": tid.strip(), "code": code.strip()})
                elif line.startswith("assert"):
                    tests.append({"id": f"p{len(tests)+1}", "code": line})
            out["public_tests"] = tests
        if found["verdict"]:
            out["verdict"] = found["verdict"].group(1).strip().upper()
        return out
    return extract_json(text)


def extract_json(text: str) -> dict | None:
    """First balanced {...} object in the text, parsed; None if none parses."""
    for m in _JSON_START.finditer(text):
        depth, in_str, esc = 0, False, False
        for i in range(m.start(), len(text)):
            c = text[i]
            if in_str:
                if esc: esc = False
                elif c == "\\": esc = True
                elif c == '"': in_str = False
            elif c == '"': in_str = True
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[m.start():i + 1])
                    except json.JSONDecodeError:
                        break
    return None
