import asyncio
from collections import Counter

import pytest

from experiments.project_information import full, run
from src.coding.coordination import files
from src.harness.project_probes import compile_project


def test_jobs_caps_and_contrasts():
    jobs = list(run.jobs())
    assert (
        len(set(jobs)) == len(jobs) == len(run.CASES) * len(run.ARMS) * len(run.MODELS)
    )
    assert Counter(c.domain for c in run.CASES.values()) == {
        "project": 3,
        "science": 3,
        "algorithms": 3,
    }
    for model in run.MODELS:
        arms = {a: run.settings(a, model) for a in run.ARMS}
        assert arms["recursive"] == {**arms["previous"], "swarm_project_probes": True}
        for key in (
            "model",
            "max_total_tokens",
            "max_cost_usd",
            "max_wall_seconds",
            "max_output_tokens",
            "max_turns",
        ):
            assert len({c[key] for c in arms.values()}) == 1
        assert {
            c["orchestration"]["allocation"]["max_model_calls"] for c in arms.values()
        } == {12}
    rows = [
        {"case": k, "model": m, "arm": a, "ok": (a == "recursive")} for k, m, a in jobs
    ]
    assert run.compare(rows, "solo")["passes"]
    with pytest.raises(ValueError):
        run.compare(rows[:-1], "solo")
    for row in rows:
        row["ok"] = True
    assert not run.compare(rows, "solo")["passes"]


def test_visible_inputs_and_negative_control():
    for k, c in run.CASES.items():
        assert c.independent not in c.goal()
        assert {p for p in files(c.goal()) if p.endswith(".py")} == set(c.targets)
        p = compile_project(c.goal(), c.targets, ["public"])
        assert bool(p) == (k != "events")
        if p:
            assert len(p.laws) == c.prompt.count(" for all ")
        compile(c.public + "\n" + c.independent, "test", "exec")


def test_preview_isolated_public_vs_hidden(tmp_path):
    c = run.CASES["paths"]
    a, b = c.targets
    ws = full.Lab(tmp_path, tmp_path / ".sea" / "lab", {"public": ["public"]})
    ws.case = c
    try:
        stub = "def escape(x): return x\ndef unescape(x): return x"
        (tmp_path / a).write_text(stub)
        draft = "def pack(xs): return '/a~1b/~0'\ndef unpack(x): return []\ndef single(x): return x"
        assert asyncio.run(ws.preview_candidate("public", b, draft))["ok"]
        assert not asyncio.run(ws.preview_candidate("public", b, "pass"))["ok"]
        assert not asyncio.run(run.grade(c, {a: stub, b: draft}, True))["ok"]
        assert (
            not (tmp_path / b).exists()
            and (tmp_path / a).read_text() == stub
            and not ws.passed
        )
        with pytest.raises(ValueError):
            asyncio.run(ws.preview_candidate("public", a, draft))
    finally:
        ws._scratch.cleanup()


def test_new_tasks_share_delivery_policy_and_caps():
    from experiments.project_information import transfer

    assert set(transfer.CASES).isdisjoint(run.CASES)
    with transfer.study():
        assert len(set(run.jobs())) == 72
        for model in run.MODELS:
            for a in run.ARMS:
                cfg = run.settings(a, model)
                assert cfg["bounded_build"] and cfg["check_receipt"]
                assert (
                    cfg["max_total_tokens"] == 64000
                    and cfg["orchestration"]["allocation"]["max_model_calls"] == 12
                )
        for c in run.CASES.values():
            assert c.independent not in c.goal()
            assert {p for p in files(c.goal()) if p.endswith(".py")} == set(c.targets)
            assert compile_project(c.goal(), c.targets, ["public"])
            compile(c.public + "\n" + c.independent, "tests", "exec")


def test_preview_audits_and_saved_replay():
    from experiments.project_information import report

    for folder in (run.ROOT, full.ROOT):
        data = report.audit(folder)
        assert len(data) == 108
        for name in ("replay.json", "multiscale.json"):
            assert sum(report.read_check(folder, name, data).values()) == len(data)
        if folder == full.ROOT:
            counts = report.summary(data)
            assert all(counts[a]["previews"] for a in ("flat", "previous", "recursive"))
            assert counts["recursive"]["probes"] and not counts["previous"]["probes"]
