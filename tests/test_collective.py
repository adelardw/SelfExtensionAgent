import asyncio
import itertools

import pytest

from src.harness.collective import Bid, Collective, Preferences, choose, infer
from src.harness.contracts import Allocation, Evidence, Unit, discover
from src.harness.recovery import fingerprint
from src.harness.recursive import Candidate, Job


def test_dp_against_exhaustive():
    import random

    rng = random.Random(72981)
    for _ in range(120):
        groups = [
            [
                Bid(str(i), "reason", "low", rng.randrange(1, 4), rng.randrange(-5, 12))
                for _ in range(3)
            ]
            for i in range(rng.randrange(1, 6))
        ]
        slots, cap = rng.randrange(6), rng.randrange(11)
        value, plan = choose(groups, slots, cap)
        assert (
            len(plan) <= slots
            and sum(b.cost for b in plan) <= cap
            and len({b.target for b in plan}) == len(plan)
        )
        assert (
            value
            == sum(b.gain for b in plan)
            == max(
                sum(b.gain for b in row if b)
                for row in itertools.product(*[[None, *g] for g in groups])
                if sum(bool(b) for b in row) <= slots
                and sum(b.cost for b in row if b) <= cap
            )
        )


def test_scoped_memory(tmp_path):
    p = tmp_path / "a.json"
    k = fingerprint(1)
    pref = Preferences(p, k)
    pref.update({"reason/low": -50})
    assert Preferences(p, k).bias["reason/low"] == -4
    assert not Preferences(p, fingerprint(2)).bias
    p.write_text("corrupt")
    offline = Preferences(p, k)
    offline.update({"reason/low": 1})
    assert offline.offline and p.read_text() == "corrupt"


def test_modes_and_routing():
    units = [Unit("a", "x"), Unit("b", "x", ("a",))]

    def jobs():
        return [
            Job(
                "repair",
                {"possible_issues": {}, "interfaces": {"a": "x", "b": "x", "c": "x"}},
                "low",
                "fix",
            )
            for _ in units
        ]

    team = Collective(units, [])
    team.losses.update({"b": 1})
    team.notes["a"] = (fingerprint("base"), "left", {"a"})
    plan = team.plan(units, jobs(), 7)
    assert [(b.role, b.effort) for b in plan] == [("repair", "low"), ("reason", "high")]
    work = team.prepare(units, jobs(), plan, "base", {"a"})
    assert set(work[0][1].context["interfaces"]) == {"a"}
    assert work[1][1].context["possible_issues"]["dependency_evidence"]
    assert not team.prepare(units, jobs(), plan, "other", {"a"})[1][1].context[
        "possible_issues"
    ]
    team.last = {"a": "left", "b": "right"}
    assert team.routes(
        units, "main", {"main": 0, "left": 1, "right": 2}, 2, lambda _: 2, False
    ) == ["left", "main"]


def ev(src, passed=(), failed=("check",), actor="main"):
    return Evidence(
        Candidate(actor, src, not failed), frozenset(passed), frozenset(failed)
    )


@pytest.mark.parametrize("regression", [False, True])
def test_grow_tool(regression):
    src = "def a(x):return x+1\ndef b(y):return y+1"
    called = []

    async def dispatch(parent, jobs):
        called.extend(jobs)
        return [(str(len(called)), "def a(x):return x*2")]

    async def verify(actor, text):
        if "y * 2" in text:
            return (
                ev(text, (), ("a",), actor)
                if regression
                else ev(text, ("a", "b"), (), actor)
            )
        return ev(text, ("a",), ("b",), actor)

    p = Allocation(3, 1, 2)
    result = asyncio.run(
        p.solve(
            ev(src),
            discover(src, "")[1],
            dispatch,
            verify,
            lambda _: 1,
            coordinated=True,
            adaptive=True,
        )
    )
    assert bool(result) != regression
    assert sum(e["kind"] == "reuse" for e in p.events) == 1
    assert p.left == (0 if regression else 2)
    assert not infer("def a(x):return x+1", "def a(x):return open(x)")


def test_recover_one_worker_keeps_sibling():
    src = "def a(x):return x\ndef b(y):return y"
    calls = []

    async def dispatch(parent, jobs):
        calls.append((parent, [j.context.get("target_function") for j in jobs]))
        if len(calls) == 1:
            return [("a1", "def a(x):return 2"), None]
        return [("b2", "def b(y):return 2")]

    async def verify(actor, text):
        if text.count("return 2") == 2:
            return ev(text, ("a", "b"), (), actor)
        return ev(text, ("a",), ("b",), actor)

    p = Allocation(4, 2, 2)
    result = asyncio.run(
        p.solve(
            ev(src),
            discover(src, "")[1],
            dispatch,
            verify,
            lambda _: 2,
            coordinated=True,
            adaptive=True,
        )
    )
    assert result and p.left == 1 and calls == [("main", ["a", "b"]), ("main", ["b"])]
    assert any(e["kind"] == "recover" for e in p.events)


def test_parallel_subswarms_with_parent_return():
    src = "def a(x):return x\ndef b(y):return y"
    reached = asyncio.Event()
    parents = set()
    n = 0

    async def dispatch(parent, jobs):
        nonlocal n
        n += len(jobs)
        if n == 2:
            return [("left", "def a(x):return 1"), ("right", "def b(y):return 1")]
        if parent != "main":
            parents.add(parent)
            if len(parents) == 2:
                reached.set()
            await asyncio.wait_for(reached.wait(), 2)
            return [
                (
                    parent + "2",
                    "def a(x):return 2" if parent == "left" else "def b(y):return 2",
                )
            ]
        assert len(jobs) == 1
        return [("done", src.replace("return x", "return 4"))]

    async def verify(actor, text):
        return ev(text, (), () if "return 4" in text else ("check",), actor)

    p = Allocation(5, 2, 2)
    r = asyncio.run(
        p.solve(
            ev(src),
            discover(src, "")[1],
            dispatch,
            verify,
            lambda _: 2,
            coordinated=True,
            adaptive=True,
            concurrent=True,
        )
    )
    assert r and parents == {"left", "right"} and n == 5
    assert max(p.level.values()) == 2 and p.left == 0


def test_drop_and_steer():
    src = "def a(x):return x\ndef b(y):return y"

    async def dispatch(parent, jobs):
        raise ConnectionError()

    async def verify(actor, text):
        raise AssertionError

    p = Allocation(4, 2, 2)
    assert (
        asyncio.run(
            p.solve(
                ev(src),
                discover(src, "")[1],
                dispatch,
                verify,
                lambda _: 2,
                coordinated=True,
                adaptive=True,
            )
        )
        is None
    )
    assert p.left == 0 and any(e["kind"] == "recover" for e in p.events)


def test_real_harness_effort_and_horizontal(tmp_path, monkeypatch):
    import sys

    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    levels = {}

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            if _active.get() != "main":
                import json

                target = json.loads(messages[-1]["content"])["target_function"]
                levels[target] = effort
                return schema(
                    content={"a": "def a(x):return x", "b": "def b(x):return a(x)*2"}[
                        target
                    ]
                )
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    cfg = {
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy; m=runpy.run_path('answer.py'); assert m['b'](3)==6",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 6,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "planning": "adaptive",
        "bounded_build": True,
        "dynamic_reasoning": {"enabled": False},
        "orchestration": {
            "enabled": True,
            "local_slots": 2,
            "allocation": {
                "enabled": True,
                "max_model_calls": 14,
                "integration_calls": 4,
            },
        },
    }
    model = Model(
        original="def a(x):return 0\ndef b(x):return a(x)",
    )
    r = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create answer.py implementing a and b. Check unit."
        )
    )
    assert r["status"] == "done" and levels == {"a": "low", "b": "medium"}
    assert any(e["kind"] == "contract-allocation" for e in r["swarm_search"])


def test_horizontal_only_on_same_state():
    src = "def a(x):return x\ndef b(y):return a(y)"
    calls = []

    async def dispatch(parent, jobs):
        calls.append(jobs)
        if len(calls) == 1:
            return [("worker", "def a(x):return 3")]
        return [("next", "def b(y):return a(y)*2")]

    async def verify(actor, text):
        if "* 2" in text:
            return ev(text, ("a", "b"), (), actor)
        return ev(text, ("a",), ("b",), actor)

    p = Allocation(4, 1, 3)
    r = asyncio.run(
        p.solve(
            ev(src),
            discover(src, "")[1],
            dispatch,
            verify,
            lambda _: 1,
            coordinated=True,
            adaptive=True,
        )
    )
    assert r and calls[1][0].context["possible_issues"]["dependency_evidence"] == [
        {"unit": "a", "gained": ["a"]}
    ]
    assert any(e["kind"] == "horizontal" for e in p.events)
