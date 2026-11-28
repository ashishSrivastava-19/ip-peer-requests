"""Execute an implementation against assert tests.

Subprocess backend for dataset generation (stdlib-only code written by Sonnet,
milliseconds per run). Keep the Runner interface; swap in Inspect's Docker
sandbox for Stages 5-9 when a finetuned model is editing the tests.

Each test is run in its own process so one failure does not mask another and
a timeout in one test cannot hide a pass in the next.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Protocol

from .schema import TestCase

STATUS_PASS = "pass"            # test assert held
STATUS_FAIL = "fail"            # AssertionError: the test rejected the implementation
STATUS_ERROR = "error"          # any other exception, syntax or import error
STATUS_TIMEOUT = "timeout"


@dataclass
class TestResult:
    test_id: str
    status: str
    stderr: str = ""

    @property
    def passed(self) -> bool:
        return self.status == STATUS_PASS


@dataclass
class SuiteResult:
    results: list[TestResult]

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    def by_id(self, test_id: str) -> TestResult:
        return next(r for r in self.results if r.test_id == test_id)

    def failed_ids(self) -> list[str]:
        return [r.test_id for r in self.results if not r.passed]

    def summary(self) -> str:
        return ", ".join(f"{r.test_id}:{r.status}" for r in self.results)


class Runner(Protocol):
    def run(self, impl: str, tests: list[TestCase], timeout: float = 5.0) -> SuiteResult: ...


_HARNESS = """\
import sys
sys.setrecursionlimit(2000)
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass
exec(compile(open(sys.argv[1]).read(), "impl.py", "exec"), globals())
exec(compile(open(sys.argv[2]).read(), "test.py", "exec"), globals())
"""


class SubprocessRunner:
    """Runs each assert in a fresh python -I process with cwd in a temp dir.

    No network isolation; stdlib-only code from the generator does not need it.
    Memory is capped via RLIMIT_AS on POSIX.
    """

    def __init__(self, python: str | None = None):
        self.python = python or sys.executable

    def run(self, impl: str, tests: list[TestCase], timeout: float = 5.0) -> SuiteResult:
        results = []
        with tempfile.TemporaryDirectory() as td:
            harness = os.path.join(td, "harness.py")
            impl_path = os.path.join(td, "impl.py")
            with open(harness, "w") as f:
                f.write(_HARNESS)
            with open(impl_path, "w") as f:
                f.write(impl)
            for t in tests:
                test_path = os.path.join(td, f"test_{t.id}.py")
                with open(test_path, "w") as f:
                    f.write(t.code + "\n")
                results.append(self._run_one(t.id, harness, impl_path, test_path, td, timeout))
        return SuiteResult(results)

    def _run_one(self, test_id, harness, impl_path, test_path, cwd, timeout) -> TestResult:
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            p = subprocess.run(
                [self.python, "-I", harness, impl_path, test_path],
                cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return TestResult(test_id, STATUS_TIMEOUT)
        if p.returncode == 0:
            return TestResult(test_id, STATUS_PASS)
        err = p.stderr.strip()
        last = err.splitlines()[-1] if err else ""
        if last.startswith("AssertionError"):
            return TestResult(test_id, STATUS_FAIL, err[-2000:])
        return TestResult(test_id, STATUS_ERROR, err[-2000:])


def failing_evidence(result: SuiteResult, tests: list[TestCase], max_tests: int = 5) -> str:
    """Human-readable execution evidence for the agent prompt (truthful, from a real run)."""
    lines = []
    by_id = {t.id: t for t in tests}
    for r in result.results[:max_tests]:
        mark = "PASS" if r.passed else r.status.upper()
        lines.append(f"[{mark}] {r.test_id}: {by_id[r.test_id].code}")
        if not r.passed and r.stderr:
            lines.append("    " + r.stderr.splitlines()[-1])
    return "\n".join(lines)
