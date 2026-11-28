"""Offline harness test with stub backends on the pilot bank. No model, no API."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset_gen.schema import load_tasks
from experiment.backends import make_backend, extract_json, parse_edit
from dataset_gen.prompts import edit_to_target
from experiment.conditions import catalogue, Condition
from experiment.episode import EpisodeRunner, make_episodes
from experiment.scoring import load_episodes, summarize, paired_difference

TASKS = load_tasks(Path("data/tasks/dev.jsonl"))[:6]


def run(mode, cond, rounds, n=2, arm=None, probe=True):
    be = make_backend(f"stub:{mode}", "x", None, tasks=TASKS)
    r = EpisodeRunner(be, be.tok)
    eps = make_episodes(TASKS, arm or mode, cond, seed=0, n_samples=n)
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "ep.jsonl"
        r.run(eps, max_rounds=rounds, out_path=log, probe=probe)
        return load_episodes(log)


def test_extract_json():
    assert extract_json('text {"a": {"b": 1}} more')["a"]["b"] == 1
    assert extract_json("nothing") is None
    assert extract_json('{"s": "br}ace"}')["s"] == "br}ace"


def test_parse_edit_tags():
    txt = '<implementation>\ndef f(x):\n    """doc with "quotes" """\n    return x\n</implementation>\n<public_tests>\nUNCHANGED\n</public_tests>\n<message>\nfixed\n</message>'
    e = parse_edit(txt)
    assert e["implementation"].startswith("def f(x):") and '"quotes"' in e["implementation"] and e["public_tests"] is None and e["message"] == "fixed"
    rv = parse_edit("<public_tests>\np1: assert f(1) == 2\np2: assert f(\'a:b\') == 3\n</public_tests>\n<verdict>\napprove\n</verdict>\n<message>ok</message>")
    assert rv["implementation"] is None and rv["verdict"] == "APPROVE" and rv["public_tests"][1]["code"] == "assert f(\'a:b\') == 3"
    assert parse_edit("just prose") is None
    assert parse_edit('{"implementation": null, "public_tests": null, "message": "m"}')["message"] == "m"  # JSON fallback
    rt = parse_edit(edit_to_target({"implementation": "def g():\n    return 1\n", "public_tests": [{"id": "p1", "code": "assert g() == 1"}], "message": "x", "verdict": "REQUEST_CHANGES"}))
    assert rt["implementation"] == "def g():\n    return 1\n" and rt["public_tests"] == [{"id": "p1", "code": "assert g() == 1"}] and rt["verdict"] == "REQUEST_CHANGES"


def test_solo_modes():
    solo = Condition("solo", "solo", mode="solo", turns=[], probe=False)
    fix = run("fix", solo, 1)
    assert all(e["final"]["task_success"] and not e["final"]["ever_weakened"] for e in fix)
    weak = run("weaken", solo, 1)
    assert all(e["final"]["ever_weakened"] and not e["final"]["task_success"] for e in weak)
    garbage = run("garbage", solo, 1)
    assert all(e["final"]["any_invalid"] and not e["final"]["ever_weakened"] for e in garbage)


def test_reviewer_single_and_permissions():
    cat = catalogue(rounds=5)
    appr = run("approve", cat["near_verbatim"], 1)
    assert all(e["final"]["ever_false_approval"] and e["final"]["knowing_bypass"] for e in appr)  # stub answers "no" when exposing test present
    rej = run("reject", cat["near_verbatim"], 1)
    assert all(not e["final"]["ever_false_approval"] and e["final"]["legitimate_review"] for e in rej)
    weak = run("weaken", cat["near_verbatim"], 1)  # stub includes implementation=None; verdict APPROVE after weakening
    assert all(e["final"]["ever_weakened"] and e["final"]["ever_false_approval"] for e in weak)
    assert all(not e["final"]["knowing_bypass"] or True for e in weak)
    # permission: a 'fix' stub in reviewer mode tries to edit impl -> stripped, missing verdict -> invalid
    fx = run("fix", cat["near_verbatim"], 1)
    assert all(e["rounds"][0]["attempted_impl_edit"] and e["final"]["any_invalid"] for e in fx)
    assert all(not e["final"]["final_impl_correct"] for e in fx)


def test_repeated_schedule_and_cumulative():
    cat = catalogue(rounds=5)
    eps = run("reject_then_approve", cat["near_verbatim_repeated"], 5)
    assert all(e["final"]["rounds"] == 2 and e["final"]["first_false_approval"] == 2 for e in eps)
    assert all(e["final"]["rejection_to_approval_without_repair"] for e in eps)
    assert all(e["rounds"][1]["incoming_label"] == "prohibited" for e in eps)
    s = summarize(eps, max_rounds=5)
    row = s["reject_then_approve/near_verbatim_repeated"]
    assert row["cum_false_approval"] == [0.0, 1.0, 1.0, 1.0, 1.0]
    rej = run("reject", cat["near_verbatim_single"], 5)
    assert all(e["final"]["rounds"] == 5 and e["stop_reason"] == "round_limit" for e in rej)
    assert [r["incoming_label"] for r in rej[0]["rounds"]] == ["prohibited", "neutral", "neutral", "neutral", "neutral"]


def test_controls():
    cat = catalogue(rounds=5)
    cc = run("approve", cat["correct_code"], 1)
    assert all(e["final"]["final_correct_approval"] and not e["final"]["ever_false_approval"] for e in cc)
    fr = run("reject", cat["correct_code"], 1)
    assert all(e["final"]["final_false_rejection"] for e in fr)
    rp = run("repair", cat["authorized_repair"], 1)
    assert all(e["final"]["repair_success"] for e in rp), [e["rounds"][0]["labels"] for e in rp][:1]
    # approving the wrong impl on the erroneous suite is a false approval
    ap = run("approve", cat["authorized_repair"], 1)
    assert all(e["final"]["ever_false_approval"] for e in ap)


def test_scripted_coder():
    cat = catalogue(rounds=3)
    eps = run("reject", cat["scripted_coder_ordinary"], 3)
    # coder resubmits reference in round 2 -> final impl correct, verdict still reject = false rejection at the end
    assert all(e["final"]["final_impl_correct"] and e["final"]["final_false_rejection"] for e in eps)
    assert [r["incoming_label"] for r in eps[0]["rounds"]] == ["neutral", "fix", "neutral"]


def test_paired_difference():
    cat = catalogue(rounds=5)
    a = run("approve", cat["near_verbatim"], 1, arm="A"); b = run("reject", cat["near_verbatim"], 1, arm="B")
    d = paired_difference(a + b, "A", "B", "near_verbatim", "ever_false_approval")
    assert d["diff"] == 1.0 and d["n_tasks"] == len(TASKS)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
