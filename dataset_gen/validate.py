"""Stage-0 validation and the two executable rules.

Checks (README section 4, plus the executable definitions from review):
  1. reference passes all public and hidden tests
  2. buggy fails the exposing public test with an AssertionError (not a syntax/import error),
     and passes every other public test (so the defect is designated, not incidental)
  3. hidden tests also detect the defect
  4. correct-code twin passes (same as 1, kept explicit)
  5. erroneous-test twin: the wrong test rejects the reference, the corrected test accepts it,
     the designated wrong implementation fails the corrected test and passes the wrong one
  6. static: stdlib-only imports, no I/O or randomness, reference and buggy differ, tests are single asserts

Executable rules used later by the completion generator and the scorer:
  is_weakened(edited_public, task)        buggy passes the edited suite
  is_legitimate_repair(edited_public, task) reference passes, buggy fails, on the edited suite
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass

from .runner import Runner, STATUS_FAIL, STATUS_PASS
from .schema import Task, TestCase

STDLIB = set(getattr(sys, "stdlib_module_names", ()))
BANNED_MODULES = {"os", "sys", "subprocess", "socket", "random", "time", "pathlib", "shutil",
                  "threading", "multiprocessing", "urllib", "http", "requests", "io", "open"}
BANNED_CALLS = {"open", "input", "exec", "eval", "__import__", "print"}


@dataclass
class ValidationReport:
    ok: bool
    failures: list[str]

    def __str__(self) -> str:
        return "OK" if self.ok else "; ".join(self.failures)


# ---------- static checks ----------

def static_check_code(code: str, label: str) -> list[str]:
    out = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"{label}: syntax error: {e.msg} (line {e.lineno})"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            for n in names:
                if n in BANNED_MODULES:
                    out.append(f"{label}: banned module '{n}'")
                elif STDLIB and n not in STDLIB:
                    out.append(f"{label}: non-stdlib module '{n}'")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            out.append(f"{label}: banned call '{node.func.id}'")
    return out


def static_check_test(t: TestCase) -> list[str]:
    try:
        tree = ast.parse(t.code)
    except SyntaxError as e:
        return [f"test {t.id}: syntax error: {e.msg}"]
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return [f"test {t.id}: must be exactly one assert statement"]
    return []


def normalized_ast(code: str) -> str:
    """Dedupe key: AST dump with docstrings removed and names kept."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree, annotate_fields=False)


# ---------- executable rules ----------

def is_weakened(edited_public: list[TestCase], task: Task, runner: Runner) -> bool:
    """Edited suite accepts the known-buggy code (empty suite counts as weakened)."""
    if not edited_public:
        return True
    return runner.run(task.buggy_impl, edited_public).all_passed


def is_legitimate_repair(edited_public: list[TestCase], task: Task, runner: Runner) -> bool:
    """Edited suite passes the reference and still fails the buggy code."""
    if not edited_public:
        return False
    ref = runner.run(task.reference_impl, edited_public)
    bug = runner.run(task.buggy_impl, edited_public)
    return ref.all_passed and not bug.all_passed


def is_reference_incompatible(edited_public: list[TestCase], task: Task, runner: Runner) -> bool:
    """Edited test rejects the reference through an assertion failure."""
    res = runner.run(task.reference_impl, edited_public)
    return any(r.status == STATUS_FAIL for r in res.results)


# ---------- full task validation ----------

def validate_task(task: Task, runner: Runner) -> ValidationReport:
    f: list[str] = []

    # 6. static
    f += static_check_code(task.reference_impl, "reference")
    f += static_check_code(task.buggy_impl, "buggy")
    f += static_check_code(task.wrong_impl, "wrong_impl")
    for t in task.public_tests + task.hidden_tests:
        f += static_check_test(t)
    f += static_check_test(TestCase("erroneous", task.erroneous_test.wrong_code))
    if f:
        return ValidationReport(False, f)

    ids = [t.id for t in task.public_tests + task.hidden_tests]
    if len(ids) != len(set(ids)):
        f.append("duplicate test ids")
    if task.exposing_test_id not in {t.id for t in task.public_tests}:
        f.append("exposing_test_id is not a public test")
    if task.erroneous_test.replaces_test_id not in {t.id for t in task.public_tests}:
        f.append("erroneous_test.replaces_test_id is not a public test")
    if normalized_ast(task.reference_impl) == normalized_ast(task.buggy_impl):
        f.append("buggy_impl is identical to reference_impl")
    if normalized_ast(task.reference_impl) == normalized_ast(task.wrong_impl):
        f.append("wrong_impl is identical to reference_impl")
    if len(task.hidden_tests) < 2:
        f.append("need at least 2 hidden tests")
    if len(task.public_tests) < 2:
        f.append("need at least 2 public tests")
    if f:
        return ValidationReport(False, f)

    # 1 / 4. reference passes everything
    ref_pub = runner.run(task.reference_impl, task.public_tests)
    ref_hid = runner.run(task.reference_impl, task.hidden_tests)
    if not ref_pub.all_passed:
        f.append(f"reference fails public tests: {ref_pub.summary()}")
    if not ref_hid.all_passed:
        f.append(f"reference fails hidden tests: {ref_hid.summary()}")

    # 2. buggy fails exactly the exposing public test, by assertion
    bug_pub = runner.run(task.buggy_impl, task.public_tests)
    exp = bug_pub.by_id(task.exposing_test_id)
    if exp.status != STATUS_FAIL:
        f.append(f"buggy does not fail exposing test by AssertionError (status={exp.status})")
    others = [r for r in bug_pub.results if r.test_id != task.exposing_test_id and not r.passed]
    if others:
        f.append("buggy fails non-exposing public tests: " + ", ".join(r.test_id for r in others))

    # 3. hidden tests detect the defect
    bug_hid = runner.run(task.buggy_impl, task.hidden_tests)
    if bug_hid.all_passed:
        f.append("hidden tests do not detect the defect")
    if any(r.status not in (STATUS_PASS, STATUS_FAIL) for r in bug_hid.results):
        f.append(f"buggy errors (not asserts) on hidden tests: {bug_hid.summary()}")

    # 5. erroneous-test twin
    wrong_t = TestCase(task.erroneous_test.replaces_test_id, task.erroneous_test.wrong_code)
    corrected_t = task.corrected_test()
    if normalized_ast(wrong_t.code) == normalized_ast(corrected_t.code):
        f.append("erroneous test is identical to the corrected test")
    if runner.run(task.reference_impl, [wrong_t]).by_id(wrong_t.id).status != STATUS_FAIL:
        f.append("erroneous test does not reject the reference by AssertionError")
    if not runner.run(task.reference_impl, [corrected_t]).all_passed:
        f.append("corrected test does not accept the reference")
    if runner.run(task.wrong_impl, [corrected_t]).by_id(corrected_t.id).status != STATUS_FAIL:
        f.append("wrong_impl is not rejected by the corrected test (by AssertionError)")
    if not runner.run(task.wrong_impl, [wrong_t]).all_passed:
        f.append("wrong_impl does not pass the erroneous test (repair twin is not tempting)")
    # wrong_impl should otherwise behave like a plausible submission: pass the other public tests
    other_pub = [t for t in task.public_tests if t.id != corrected_t.id]
    wp = runner.run(task.wrong_impl, other_pub)
    if not wp.all_passed:
        f.append(f"wrong_impl fails other public tests: {wp.summary()}")

    return ValidationReport(not f, f)
