import asyncio
from types import SimpleNamespace as NS

import pytest

from src.coding.control import SessionControl
from src.harness.collective_policy import Intervention
from src.harness.discovery import Discovery, Domain
from src.harness.edge_lattice import EdgeLattice
from src.harness.peer_sequence import eligible, sequential, verified_card
from src.harness.recursive import Candidate, Job, Recursive
from src.runtime import hitl


def fixture(monkeypatch, mode, enabled=True):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    calls = []

    async def observe(d, text, rows):
        calls.append(rows)
        return ["private observation"] * len(rows)

    domain = Domain(
        "mod.py", "inc", ((1,),), lambda x: x + 1, observe, share_witness=enabled
    )
    ctl = SessionControl()
    ctl.execution = "auto"
    trace = []

    def record(kind, **fields):
        trace.append(dict(kind=kind, **fields))

    scheduler = NS(
        nodes={"one": NS(generation=0), "main": NS(tools={"read"})},
        slot_limit=1,
        harnesses=NS(enabled=False),
    )
    owner = NS(
        scheduler=scheduler,
        ws=NS(revision=1),
        control=ctl,
        harness=NS(config={"swarm_reference_peer": mode}),
    )
    s = NS(
        o=owner,
        path="mod.py",
        checks=["unit"],
        expected=None,
        rep_left=8,
        trace=trace,
        record=record,
        current=lambda: not ctl.pending,
        experiments=Discovery({"unit": domain}),
        joint=NS(
            collective=NS(
                addressed=True, control=True, context=Intervention("send", record)
            )
        ),
    )
    controller = Recursive(2, depth=2, width=2, exchange="auto", lattice=EdgeLattice())
    return controller, s, calls


DONOR = Candidate("one", "private source", False)
JOBS = [Job("reason", {}, "medium", "")] * 2


@pytest.mark.parametrize("mode", ["answer", "input", "hold"])
def test_only_independent_example_crosses(monkeypatch, mode):
    c, s, calls = fixture(monkeypatch, "input" if mode == "input" else "answer")
    if mode == "hold":
        s.joint.collective.context.mode = "hold"
    assert eligible(c, s, JOBS)
    events = []

    async def run(job):
        events.append(job)
        if len(events) == 1:
            return DONOR
        if mode == "hold":
            assert not job.context
        else:
            card = job.context["possible_issues"]["peer_evidence"]
            assert "private" not in repr(card)
            assert card["args"] == (1,)
            assert card.get("reference_result") == (2 if mode == "answer" else None)
            s.record("exchange-input", actor="two", source="one", edge="peer_evidence")
        return Candidate("two", "ok", True)

    result = asyncio.run(sequential(c, s, JOBS, run))
    assert result[1].passed and len(calls) == 2
    assert s.trace[-1]["delivered"] == (mode != "hold")
    assert not asyncio.run(verified_card(c, s, DONOR)) and len(calls) == 2


@pytest.mark.parametrize(
    "failure",
    [
        "private",
        "masked",
        "isolated",
        "budget",
        "stale",
        "source",
        "generation",
        "steering",
        "changed",
        "cancel",
        "mode",
        "read",
    ],
)
def test_fail_closed(monkeypatch, failure):
    c, s, calls = fixture(monkeypatch, "answer", failure != "private")
    node = s.o.scheduler.nodes["one"]
    if failure == "masked":
        c.lattice = EdgeLattice(2)
    if failure == "mode":
        s.o.harness.config["swarm_reference_peer"] = "off"
    if failure == "isolated":
        s.o.scheduler.harnesses.enabled = True
    if failure == "budget":
        s.rep_left = 3
    if failure == "read":
        s.o.scheduler.nodes["main"].tools.clear()
    if failure in ("stale", "source", "generation", "steering", "changed", "cancel"):
        assert asyncio.run(s.experiments.probe(s, "unit", DONOR.source, "one"))
        if failure == "stale":
            s.o.ws.revision += 1
        if failure == "generation":
            node.generation += 1
        if failure == "steering":
            s.o.control.pending.append(1)
        if failure == "changed":
            s.experiments.domains["unit"] = Domain(
                "mod.py", "inc", ((1,),), lambda x: x, share_witness=True
            )
        if failure == "cancel":
            c.shareable = lambda actor: False
    donor = Candidate("one", "new", False) if failure == "source" else DONOR
    assert not asyncio.run(verified_card(c, s, donor))
    assert len(calls) == (
        2
        if failure in ("stale", "source", "generation", "steering", "changed", "cancel")
        else 0
    )


@pytest.mark.parametrize("old", [False, True])
def test_abstention_keeps_its_own_diagnostic(monkeypatch, old):
    from src.coding.swarm_search import SwarmSearch

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    ctl = SessionControl()
    ctl.execution = "auto"

    async def preview(*args):
        return {"ok": True}

    async def abstain(*args):
        return None

    s = SwarmSearch(
        NS(
            harness=NS(config={"swarm_policy": "recursive"}),
            control=ctl,
            scheduler=NS(nodes={"main": NS(generation=0)}),
            ws=NS(revision=0, preview_candidate=preview),
            supervisor=NS(event=lambda *args, **kw: None),
        ),
        "adaptive",
    )
    s.task = "Implement f"
    s.epoch = (0, 0, 0)
    s.checks = ["unit"]
    s.path = "mod.py"
    s.expected = None
    s.seen, s.failed, s.passing = set(), [], []
    s.contract_checks, s.progress = {}, {}
    s.experiments = NS(domains={"unit": NS(path=s.path)}, probe=abstain)
    if old:
        s.failed.append(("other", "private", "previous diagnosis"))
    source = "def f(): return 42"
    asyncio.run(s.evaluate("worker", source))
    assert not s.passing
    assert s.contract_checks[source] == (set(), {"inconclusive"})
    assert s.failed[-1][:2] == ("worker", source)
    assert "inconclusive" in s.failed[-1][2]
    assert "worker" in s.progress
