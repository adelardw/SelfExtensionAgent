"""Public observations, identical budgets and explicit withheld signals."""

import asyncio
import hashlib
import json
from itertools import product
from types import SimpleNamespace as NS

import pytest
from test_recovery_cost import router
from test_swarm_search import Script, run

from src.coding.workflows import automatic_swarm
from src.harness.evolution_runtime import (
    DEFAULT,
    SPACE,
    digest,
    evolve,
    improves,
    panel,
    read,
    score,
)
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Job, Recursive
from src.harness.repair_policy import RepairPolicy
from src.harness.verification import Verification
from src.runtime import hitl


def test_catalogue_and_validation():
    assert len(SPACE) == 72
    for contexts in product(((0, 1), (1, 0), (1, 1)), repeat=4):
        rows = [
            {"context": i, "a": a, "b": b}
            for i, (a, b) in enumerate(contexts)
            for _ in range(3)
        ]
        g, state, gap = evolve(rows)
        table = panel(rows[2::3])
        assert score(table, g)[1] == max(
            score(table, x)[1]
            for x in SPACE
            if x == DEFAULT or improves(table, x, DEFAULT)
        )
        assert gap >= 0 and g in SPACE
        if state == "accepted":
            assert improves(table, g, DEFAULT)
    # Opposite preference on the admission slice prevents promotion.
    rows = [
        {"context": 0, "a": int(i % 3 == 2), "b": int(i % 3 != 2)} for i in range(9)
    ]
    assert evolve(rows)[0] == DEFAULT


def policy(path, task):
    s = router(path).search
    s.o.harness.config.update(swarm_evolution=True, swarm_exchange="auto")
    s.task = task
    s.verification = Verification()
    s.contract_checks = {"bad": (set(), set(s.checks)), "miss": (set(), set(s.checks))}
    s.evidence = Feedback(s)
    return RepairPolicy(s)


ANCHOR = Candidate("main", "bad", False, "mismatch")
JOBS = [Job("repair", {"draft": "bad"}, "low", ""), Job("reason", {}, "low", "")]


def pair(tmp_path, task, *, admit=True, drift=False):
    p = policy(tmp_path, task)
    s = p.search
    assert len(p.choose("main", ANCHOR, JOBS)) == 2
    p.wave_result(
        [
            Candidate("a", "miss", False, "mismatch"),
            Candidate("b", "result", True, checks=2),
        ]
    )
    assert next(e for e in s.events if e["kind"] == "portfolio-credit")["twice"] == [
        0,
        4,
    ]
    p.seal("result")
    s.o.ws.passed = set(s.checks)
    if admit:
        s.verification.receipt = (
            "program.py",
            hashlib.sha256(b"result").hexdigest(),
            (0, 1),
        )
    if drift:
        s.o.ws.revision += 1
    p.confirm("test", True)
    return p.recovery.evolution.store()


def test_verified_roundtrip_scope_and_rollback(tmp_path):
    path = pair(tmp_path, "a", admit=False)
    assert not path.exists()
    pair(tmp_path, "b", drift=True)
    assert not path.exists()
    # Do not let the existing Bayesian priors influence this isolated comparison.
    for i in range(6):
        p = policy(tmp_path, str(i))
        p.path.unlink(missing_ok=True)
        pair(tmp_path, str(i))
    assert len(read(path)) == 6 and "result" not in path.read_text()
    p = policy(tmp_path, "new")
    p.table = {}
    p.choose("main", ANCHOR, JOBS)
    ev = next(e for e in p.search.events if e["kind"] == "evolution-choice")
    assert ev["applied"] or ev["audit"]
    if ev["audit"]:
        p = policy(tmp_path, "other")
        p.table = {}
    choices = p.choose("main", ANCHOR, JOBS)
    assert [j.role for j in choices] == ["reason"]
    p.wave_result([Candidate("n", "miss", False, "mismatch")])
    assert p.recovery.evolution.disabled
    p = policy(tmp_path, "1")
    p.choose("main", ANCHOR, JOBS)
    assert (
        next(e for e in p.search.events if e["kind"] == "evolution-choice")["panel"]
        == 5
    )
    p.search.o.harness.swarm_graph.checks = {"lint": digest("new command")}
    p.choose("main", ANCHOR, JOBS)
    assert [e for e in p.search.events if e["kind"] == "evolution-choice"][-1][
        "panel"
    ] == 0


def test_corrupt_memory_and_missing_pair_keep_reserves(tmp_path):
    p = policy(tmp_path, "task")
    path = p.recovery.evolution.store()
    path.write_text(json.dumps([{"id": "bad"}]))
    p.choose("main", ANCHOR, JOBS)
    p.wave_result([None, Candidate("b", "result", True)])
    assert not p.recovery.evolution.pending
    assert any(e.get("status") == "unavailable" for e in p.search.events)
    p.search.o.policy.budget.auxiliary_left = 0
    assert p.choose("main", ANCHOR, JOBS) == []
    assert read_missing(path)


def read_missing(path):
    with pytest.raises(ValueError):
        read(path)
    return "bad" in path.read_text()


@pytest.mark.parametrize("private", [True, False])
def test_root_reuses_checked_partial_only_when_shareable(private):
    c = Recursive(3, depth=1, width=2, exchange="auto")
    c.shareable = lambda actor: not private
    c.feedback = Feedback(
        NS(contract_checks={"bad": (set(), {"x", "y"}), "partial": ({"x"}, {"y"})})
    )
    packets = []

    async def dispatch(parent, jobs):
        assert parent == "main"
        packets.append(jobs[0].context)
        if len(packets) == 1:
            c.feedback.best = "partial"
            return [Candidate("a", "partial", False, "mismatch", 1), None]
        return [Candidate("b", "done", True, checks=2)]

    result = asyncio.run(c.solve(ANCHOR, dispatch, capacity=lambda _: 2))
    assert result.passed and c.left == 0
    assert packets[-1]["draft"] == ("bad" if private else "partial")


def test_cross_group_evidence_contains_no_diagnostic():
    c = Recursive(4, depth=2, width=2, exchange="auto")
    c.feedback = Feedback(
        NS(contract_checks={"bad": (set(), {"x", "y"}), "partial": ({"x"}, {"y"})})
    )
    c.parents.update(a="main", b="a")
    c.roles.update(a="reason", b="repair")
    c.remember(Candidate("b", "partial", False, "mismatch", 1))
    data = c.plan("main", ANCHOR, 2)[0].context["possible_issues"]["peer_evidence"]
    assert data == {
        "actor": "b",
        "role": "repair",
        "checks_passed": 1,
        "progress": "more_checks",
    }
    c.shareable = lambda _: False
    assert "peer_evidence" not in c.plan("main", ANCHOR, 2)[0].context.get(
        "possible_issues", {}
    )


def test_integrated_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    cfg = automatic_swarm({"orchestration": {"enabled": True}})
    assert cfg["swarm_evolution"] and cfg["orchestration"]["worker_tools"]
    off = automatic_swarm(
        {
            "orchestration": {"enabled": True},
            "project_tools": "off",
            "swarm_evolution": False,
        }
    )
    assert not off["swarm_evolution"] and not off["orchestration"]["worker_tools"]
    _, result = run(
        tmp_path,
        Script(),
        swarm_policy="recursive",
        swarm_recovery=True,
        swarm_evolution=True,
        swarm_exchange="auto",
    )
    assert result["status"] == "done"
    assert any(e["kind"] == "evolution-choice" for e in result["swarm_search"])


def test_splice_tries_another_unit_after_no_gain():
    c = Recursive(3, depth=1, width=1, exchange="auto", python=True)
    original = "def f(): return 1\ndef g(): return 0"
    donor = "def f(): return 0\ndef g(): return 2"
    evidence = NS(contract_checks={original: ({"f"}, {"g"}), donor: ({"g"}, {"f"})})
    c.feedback = Feedback(evidence)
    c.feedback.best = original
    attempts = []

    async def dispatch(parent, jobs):
        return [Candidate("a", donor, False, "mismatch", 1)]

    async def compose(text):
        attempts.append(text)
        passed = "return 1" in text and "return 2" in text
        evidence.contract_checks[text] = (
            ({"f", "g"}, set()) if passed else (set(), {"f", "g"})
        )
        return Candidate(
            "join" + str(len(attempts)), text, passed, "mismatch", 2 if passed else 0
        )

    result = asyncio.run(
        c.solve(
            Candidate("main", original, False, "f mismatch", 1),
            dispatch,
            capacity=lambda _: 1,
            compose=compose,
        )
    )
    assert result.passed and c.feedback.best == result.source
    assert [e["outcome"] for e in c.events if e["kind"] == "splice-verdict"] == [
        "regression",
        "passed",
    ]
