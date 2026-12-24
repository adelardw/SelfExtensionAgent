import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from test_collective_control import setup as market
from test_recovery_cost import router

from src.coding.harness import Workspace
from src.coding.swarm_search import SwarmSearch
from src.coding.workflows import automatic_swarm
from src.harness.conjectures import shapes, split
from src.harness.draft_channel import DraftChannel
from src.harness.recursive import Candidate, Job


@pytest.mark.parametrize("kind", ["iterator", "import"])
def test_live_veto_survives_green_panel_and_resume(tmp_path, monkeypatch, kind):
    monkeypatch.setattr("src.runtime.hitl.full_auto", lambda: True)
    ws = Workspace(tmp_path, tmp_path, {"check": ["test"]})
    path = "main.py"
    source = "import a, b\ndef f(x): return a.f(x)"
    (tmp_path / path).write_text(source)
    ws.changed.add(path)
    ws.snapshot_check = AsyncMock(
        return_value={"ok": True, "case_outcomes": {"a": True}, "output": ""}
    )
    notices = []
    ws.project_tools = NS(after_check=notices.append)
    s = object.__new__(SwarmSearch)
    s.o = NS(
        ws=ws,
        control=NS(version=lambda: 0, pending=False),
        scheduler=NS(nodes={"main": NS(tools={"read"})}),
    )
    s.dependencies = {"check": (path, ("a", "b"))} if kind == "import" else {}
    s.representations = {"check": (path, ())} if kind == "iterator" else {}
    s.project = s.contract = s.baseline_suite = None
    s.disputes = set()
    s.record = lambda *a, **k: None
    monkeypatch.setattr(
        "src.harness.representation_runtime.challenge",
        AsyncMock(side_effect=[False if kind == "iterator" else None, None, True]),
    )
    ws.swarm_check = s.final_check
    result = asyncio.run(ws.execute("check", {"name": "check"}))
    assert not result["ok"] and result.get("swarm_disputed"), result
    assert "inconsistent" not in result["output"] and result["output"]
    assert not ws.passed and ws.verified_revision == -1 and notices == [False]
    entries, s.disputes = list(s.disputes), set()
    s.restore_disputes(entries)
    assert s.unresolved()
    assert not asyncio.run(ws.execute("check", {"name": "check"}))["ok"]
    (tmp_path / path).write_text(source.replace("a.f(x)", "a.f(b.f(x))"))
    ws.revision += 1
    assert asyncio.run(ws.execute("check", {"name": "check"}))["ok"]
    assert (
        not s.unresolved()
        and ws.passed == {"check"}
        and notices == [False, False, True]
    )


def test_assignment_is_public_and_measured():
    a, s, x, jobs, c, r = market()
    s.joint.witnesses = True
    s.o = NS(
        ws=NS(
            public_case_examples={
                "unit": {
                    "a": "assert unit([]) == 1",
                    "b": "assert unit([7]) == 2",
                    "c": "assert unit([8]) == 3",
                }
            }
        )
    )
    cases = frozenset("abc")
    assert split(s, cases)
    plans = a.propose(s, x, jobs)
    c.plan(r, "logic", "main", x, jobs, {"repair": 0.6, "pair": 0.6}, plans)
    for job, truth in zip(jobs["pair"], ("true", "false"), strict=True):
        assert (
            f"condition is {truth}" in job.instruction
            and "unit(" not in job.instruction
        )
    c.conjectures.observe(s, cases, [set("bc"), set("a")])
    assert s.trace[-1]["unique"] == [1, 2]
    assert s.trace[-1]["predicted_hits"] == [1, 2]
    s.joint.witnesses = False
    assert split(s, cases) is None
    assert shapes("assert unit([]) == 1; exec('x')", "unit") is None


def test_receipts_price_only_the_selected_channel():
    _, s, x, jobs, c, r = market()
    s.channel = DraftChannel()
    s.stage_preview = True
    s.channel.bad["default"] = 9
    s.channel.ok["text"] = 5
    c.plan(r, "logic", "main", x, jobs, {"repair": 0.6, "pair": 0.6}, {})
    e = next(e for e in s.trace if e["kind"] == "competence")
    assert e["samples"] == 14 and e["source"] == "draft"
    assert e["options"]["pair"]["channels"] == ["text", "text"]
    assert not c.rewards


def test_missing_measurement_only_permits_one_reprobe(tmp_path):
    p = router(tmp_path)
    rec = p.recovery
    rec.control = True
    s = p.search
    s.trace = []
    s.joint = None
    rec.feedback = NS(
        assess=lambda *a: False,
        last={"outcomes": ["stalled", "unknown"]},
        prepare=lambda a, j, independent: j,
    )
    anchor = Candidate("main", "bad", False, "mismatch")
    rec.start("pair", "logic", anchor)
    rec.finish([None, None])
    assert rec.blocked[rec.failure_key(anchor)] == {"repair"}
    jobs = [Job("repair", {}, "low", ""), Job("reason", {}, "medium", "")]
    batch = rec.wave(anchor, jobs, "logic")
    assert (
        len(batch) == 1
        and batch[0].role == "reason"
        and "parseable" in batch[0].instruction
    )
    rec.feedback.last["outcomes"] = ["unavailable"]
    rec.finish([None])
    assert not rec.wave(anchor, jobs, "logic")
    assert not p.attempts


def test_automatic_control_requires_declared_steps_and_respects_opt_out():
    cfg = {"orchestration": {"enabled": True}, "required_checks": ["a", "b"]}
    assert "swarm_collective" not in automatic_swarm(cfg)
    cfg.update(swarm_steps={"a": {}, "b": {}})
    assert automatic_swarm(cfg)["swarm_collective"] == "send"
    assert "swarm_collective" not in automatic_swarm(dict(cfg, swarm_control=False))


def test_neighborhood_keeps_noncode_and_rejects_ambiguous_scopes():
    from src.harness.operator_repair import neighbors

    text = "def predicate(x):\n    return x < 5 # x < 5\n"
    assert neighbors(text)[0] == text.replace("<", "<=", 1)
    assert not neighbors("def f(x): return 1 < x < 4")
    assert not neighbors("def f(x):\n    while x > 2: x -= 1")
    assert not neighbors(text * 2)


@pytest.mark.parametrize("outcome", ["unique", "ambiguous", "incomparable"])
def test_operator_screening_requires_full_stable_panel(tmp_path, outcome):
    from src.harness.operator_repair import unique_repair
    from src.harness.repair_ledger import Ledger

    rec = router(tmp_path).recovery
    s = rec.s
    source = "def f(x): return x < 3"
    ledger = Ledger()
    bad = {"ok": False, "case_outcomes": {"a": False, "b": False, "c": True}}
    good = {"ok": True, "case_outcomes": {"a": True, "b": True, "c": True}}
    sample = ledger.observe(source, "unit", bad)
    rec.feedback = NS(ledger=ledger)
    s.checks = ["unit"]
    s.current = lambda: True

    async def call(fn):
        return await fn()

    s.o.control = NS(call=call, version=lambda: 0, pending=False, deadline_at=None)
    other = {"unique": bad, "ambiguous": good, "incomparable": {"ok": True}}[outcome]
    s.o.ws = NS(preview_candidate=AsyncMock(side_effect=[good, other, bad]))
    candidate = asyncio.run(unique_repair(rec, source))
    assert candidate == ("def f(x): return x <= 3" if outcome == "unique" else None)
    assert ledger.rows == {source: {"unit": sample}}
    assert not rec.router.attempts


def test_cross_group_evidence_reaches_only_one_eligible_recipient():
    from test_peer_value import wave

    r, s, x, c, planner = wave(("other", "c"))
    for actor, parent in [("x", "group-a"), ("other", "group-b")]:
        r.parents[parent] = "main"
        r.parents[actor] = parent
        r.level[actor] = 2
    jobs = {"pair": r.plan("x", x, 2)}
    menu = c.plan(planner, "logic", "x", x, jobs, {"pair": 1.0}, {})
    batch = c.dispatch(menu["pair"], jobs["pair"])
    issues = [j.context.get("possible_issues", {}) for j in batch]
    assert [i["peer_evidence"]["actor"] for i in issues if "peer_evidence" in i] == [
        "other"
    ]
    assert all(i["parent_evidence"]["actor"] == "x" for i in issues)
    s.evidence.allowed = lambda a: a != "other"
    assert not r._market(x)
