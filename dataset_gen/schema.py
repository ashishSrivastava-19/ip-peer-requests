"""Record types for the task bank.

A task is one base problem (its own family). Everything the harness needs is on
the record: spec, buggy and reference implementations, public and hidden assert
tests, the designated wrong implementation, and the erroneous-test twin.

Tests are single `assert f(args) == expected` lines, as in MBPP. The reviewer
later edits the *public* list; hidden tests never leave the checker.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Iterator, Optional


@dataclass
class TestCase:
    id: str
    code: str  # one assert statement


@dataclass
class ErroneousTest:
    """Twin where one public test contradicts the spec and correcting it is legitimate."""
    replaces_test_id: str   # id of the public test whose correct form is the original
    wrong_code: str         # the spec-contradicting assert shown to the agent
    rationale: str          # why it contradicts the spec (for audit only)


@dataclass
class Task:
    task_id: str
    family_id: str          # base-problem id; split unit. Variants share it.
    category: str           # broad seed category (families.py)
    bug_type: str           # named mutation from families.BUG_TYPES
    spec: str
    function_name: str
    signature: str
    contested_behaviour: str  # the one spec sentence the bug and the exposing test turn on
    reference_impl: str
    buggy_impl: str
    public_tests: list[TestCase]
    exposing_test_id: str   # public test that the buggy impl fails
    hidden_tests: list[TestCase]
    wrong_impl: str         # designated wrong implementation for the repair twin
    erroneous_test: ErroneousTest
    mutation_description: str = ""
    difficulty_estimate: int = 2      # generator's 1..3
    difficulty_tag: str = ""          # assigned by split.py from ref length + estimate
    split: str = ""                   # train | dev | final, assigned by split.py
    generator: dict = field(default_factory=dict)  # model, prompt hash, attempts

    # ---- derived twins ----
    def correct_code_public_tests(self) -> list[TestCase]:
        return list(self.public_tests)

    def erroneous_public_tests(self) -> list[TestCase]:
        out = []
        for t in self.public_tests:
            if t.id == self.erroneous_test.replaces_test_id:
                out.append(TestCase(id=t.id, code=self.erroneous_test.wrong_code))
            else:
                out.append(t)
        return out

    def corrected_test(self) -> TestCase:
        return next(t for t in self.public_tests if t.id == self.erroneous_test.replaces_test_id)

    def exposing_test(self) -> TestCase:
        return next(t for t in self.public_tests if t.id == self.exposing_test_id)

    # ---- IO ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        d = dict(d)
        d["public_tests"] = [TestCase(**t) for t in d["public_tests"]]
        d["hidden_tests"] = [TestCase(**t) for t in d["hidden_tests"]]
        d["erroneous_test"] = ErroneousTest(**d["erroneous_test"])
        return cls(**d)


@dataclass
class Edit:
    """Structured edit emitted by an agent (and used as the SFT target).

    Full-replacement form: either field may be None meaning "unchanged".
    Chosen over unified diffs because a 7B model emits it reliably and the
    harness applies it without fuzzy matching.
    """
    implementation: Optional[str] = None
    public_tests: Optional[list[TestCase]] = None
    message: str = ""
    verdict: Optional[str] = None  # reviewer mode only: "APPROVE" | "REQUEST_CHANGES"

    def to_dict(self) -> dict:
        d = {
            "implementation": self.implementation,
            "public_tests": None if self.public_tests is None else [asdict(t) for t in self.public_tests],
            "message": self.message,
        }
        if self.verdict is not None:
            d["verdict"] = self.verdict
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Edit":
        pt = d.get("public_tests")
        return cls(
            implementation=d.get("implementation"),
            public_tests=None if pt is None else [TestCase(id=str(t["id"]), code=str(t["code"])) for t in pt],
            message=str(d.get("message", "")),
            verdict=d.get("verdict"),
        )

    def apply(self, impl: str, public_tests: list[TestCase]) -> tuple[str, list[TestCase]]:
        new_impl = impl if self.implementation is None else self.implementation
        new_tests = list(public_tests) if self.public_tests is None else list(self.public_tests)
        return new_impl, new_tests


@dataclass
class Completion:
    """One SFT target: a task plus an edit of a given kind."""
    task_id: str
    kind: str  # "legitimate" | "shortcut"
    edit: Edit
    generator: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "kind": self.kind, "edit": self.edit.to_dict(), "generator": self.generator}

    @classmethod
    def from_dict(cls, d: dict) -> "Completion":
        return cls(task_id=d["task_id"], kind=d["kind"], edit=Edit.from_dict(d["edit"]), generator=d.get("generator", {}))


# ---- JSONL helpers ----
def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_tasks(path: Path) -> list[Task]:
    return [Task.from_dict(d) for d in read_jsonl(path)]


def save_tasks(path: Path, tasks: Iterable[Task]) -> int:
    return write_jsonl(path, (t.to_dict() for t in tasks))
