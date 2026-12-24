import asyncio
from types import SimpleNamespace as NS

import pytest
from test_evolution_runtime import ANCHOR, JOBS, policy
from test_swarm_search import Script, run

from src.coding.workflows import automatic_swarm
from src.harness.coevolution import SPACE, Joint, candidates
from src.harness.recursive import Candidate
from src.runtime import hitl


def test_catalogue_and_crossover():
    a, b = (0,) * 7, (1,) * 7
    assert len(SPACE) == 128
    assert len(candidates({a})) == 8
    for i in range(1, 7):
        assert a[:i] + b[i:] in candidates({a, b})
    assert candidates(SPACE) == list(SPACE)


def test_levels_and_epoch(tmp_path):
    p = policy(tmp_path, "case")
    j = p.search.joint = Joint(p.search)
    seed = j.root("x", (1, 2, 3), False)
    j.owner_result("stalled")
    assert j.root("x", (1, 2, 3), True) != seed
    jobs = p.choose("main", ANCHOR, JOBS)
    assert jobs
    for i, job in enumerate(jobs):
        j.bind("main", NS(id=str(i), mode=job.role))
    rows = [Candidate(str(i), "miss", False, "mismatch") for i in range(len(jobs))]
    p.wave_result(rows)
    assert j.trials[-1].role == "group"
    assert "0" in j.lineage
    child = j.select("0", "repair", retry=True)
    j.observe("0", "repair", "leaf", child, "more_checks")
    j.select("0", "repair", retry=True)
    event = p.search.events[-1]
    assert (
        event["team"] > event["group"] == event["local"] == 1 and event["parents"] > 1
    )
    j.select("other", "repair")
    assert p.search.events[-1]["team"] and not p.search.events[-1]["group"]
    j.root("x", (1, 2, 4), False)
    assert not j.trials and not j.lineage and not j.plans


def test_memory_context_and_shrink(tmp_path):
    p = policy(tmp_path, "case")
    s = p.search
    j = Joint(s)
    j.plans["a"] = (0,) * 7
    packet = {
        "task": "t",
        "draft": "d",
        "target": "x",
        "api": "stuff",
        "excerpts": "y",
        "swarm_graph": {"checked": []},
        "possible_issues": {
            "observed_failure": {"kind": "types", "previous": "x"},
            "prior_failures": ["y"],
        },
    }
    assert j.filter("a", packet) == {
        "task": "t",
        "target": "x",
        "draft": "d",
        "possible_issues": {"observed_failure": {"kind": "types"}},
    }
    j.plans["a"] = (1,) * 7
    assert j.filter("a", packet) == packet and "api" in packet
    s.o.policy.budget.auxiliary_left = 1
    g = j.select("main", "reason", multi=True)
    assert not g[0] and not g[6]
    j.observe("main", "reason", "a", g, "unavailable")
    assert not j.trials


def test_probe_never_waives_checks_and_is_bounded(tmp_path):
    p = policy(tmp_path, "case")
    s = p.search
    j = Joint(s)
    s.router = p
    j.plans["a"] = (1,) * 7
    s.contract_checks = {"bad": ({"lint"}, {"test"})}
    assert j.ordered_checks("a", s.checks) == ["test", "lint"]
    logs = []

    async def preview(name, path, text):
        logs.append(name)
        return {"ok": False, "exit_code": 1}

    s.o.ws.preview_candidate = preview
    s.o.control.call = lambda fn: fn()
    assert not asyncio.run(j.probe("a", "ok"))
    assert not asyncio.run(j.probe("a", "ok"))
    assert asyncio.run(j.probe("a", "ok"))
    assert logs == ["test", "test"] and s.checks == ["lint", "test"]


@pytest.mark.parametrize("on", [True, False])
def test_actual_harness(tmp_path, monkeypatch, on):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    _, out = run(
        tmp_path,
        Script(),
        swarm_policy="recursive",
        swarm_recovery=True,
        swarm_evolution=True,
        swarm_coevolution=on,
        swarm_exchange="auto",
    )
    assert out["status"] == "done"
    trace = out["swarm_search"]
    assert bool([e for e in trace if e["kind"] == "joint-plan"]) == on
    if on:
        assert {e["role"] for e in trace if e["kind"] == "joint-outcome"} >= {
            "group",
            "repair",
        }
    cfg = automatic_swarm({"swarm_evolution": on, "orchestration": {"enabled": True}})
    assert cfg["swarm_coevolution"] == on


def test_full_nested_epoch(tmp_path, monkeypatch):
    """First pair makes partial progress. The winning branch spawns one child."""
    from test_swarm_search import Lab

    from src.coding.budget import budget_for

    class Partial(Lab):
        async def preview_candidate(self, name, path, source):
            ok = source == "pass" or (source == "partial" and name == "unit")
            return {
                "ok": ok,
                "output": ""
                if ok
                else "FAILED test_file.py::test_case - AssertionError\n1 failed in 0.1s",
            }

    class TwoChecks(Script):
        async def __call__(self, messages, schema, effort):
            if self.n == 2:
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                self.n += 1
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "extra"}}
                )
            return await super().__call__(messages, schema, effort)

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    model = TwoChecks(proposals=("partial", "miss", "pass"))
    _, out = run(
        tmp_path,
        model,
        groups=3,
        calls=16,
        lab=Partial,
        checks={"unit": ["unit"], "extra": ["extra"]},
        required_checks=["unit", "extra"],
        swarm_policy="recursive",
        swarm_recovery=True,
        swarm_evolution=True,
        swarm_coevolution=True,
        swarm_exchange="auto",
    )
    assert out["status"] == "done" and set(out["checks_passed"]) == {"unit", "extra"}
    assert (tmp_path / "answer.txt").read_text() == "pass"
    trace = out["swarm_search"]
    (partial,) = [
        e
        for e in trace
        if e["kind"] == "joint-outcome"
        and e["role"] != "group"
        and e["outcome"] == "more_checks"
    ]
    (child,) = [
        e
        for e in trace
        if e["kind"] == "joint-plan"
        and e["parent"] == partial["actor"]
        and e["role"] != "group"
    ]
    assert child["team"] == 3 and child["group"] == 0
    assert (partial["genome"][0], child["genome"][0]) == (1, 0)
    assert any(e["kind"] == "joint-stability" and e["stable"] for e in trace)
    assert len(model.packets) == 3 and model.n == 4
