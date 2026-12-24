import asyncio

import pytest

from src.harness.loops import LoopSwarm, closure, extract

NAMES = ("a", "b")
LEFT = "def a(x): return x+1\ndef b(x): return 0"
RIGHT = "def a(x): return 0\ndef b(x): return a(x)"
GOOD = "def a(x): return x+1\ndef b(x): return a(x)"


async def verify(label, src):
    if label == "a":
        return "x + 1" in src
    return "return a(x)" in src and "x + 1" in src


def make(*replies, mode="selective", checker=verify, **kw):
    calls = []

    async def propose(req):
        calls.append(req)
        return replies[len(calls) - 1] if len(calls) <= len(replies) else ""

    return LoopSwarm(NAMES, checker, propose, mode=mode, **kw), calls


def test_cross_worker_recomposition_and_dependency_recheck():
    swarm, requests = make(LEFT, RIGHT)
    output = asyncio.run(swarm.run())
    assert output and "x + 1" in output and len(requests) == 2
    assert swarm.events[-1]["actors"] == {"a": "node-1", "b": "node-2"}
    assert swarm.events[-2]["check"] == "*" and swarm.events[-2]["ok"]
    scopes = [
        e
        for e in swarm.events
        if e.get("check") == "b" and e["kind"] == "verify" and "a" in e["bindings"]
    ]
    assert len(scopes) == 2 and scopes[0]["bindings"]["a"] != scopes[1]["bindings"]["a"]
    assert [r["ok"] for r in scopes] == [False, True]
    with pytest.raises(ValueError):
        asyncio.run(swarm.run())


def test_vertical_repair_and_scope():
    for mode in ("selective", "broadcast"):
        swarm, req = make(LEFT, LEFT, "def b(x): return a(x)", mode=mode)
        assert asyncio.run(swarm.run())
        assert req[2].targets == ("b",) and req[2].parent == "node-1"
        assert ("return 0" in req[2].context) == (mode == "broadcast")
        assert any(e["kind"] == "reuse" for e in swarm.events)
        assert swarm.spent <= 24


def test_no_stale_success_and_no_bypass():
    async def unknown(*args):
        return None

    swarm, calls = make(GOOD, GOOD, checker=unknown)
    assert asyncio.run(swarm.run()) is None and swarm.invalid and len(calls) == 2
    state = [True]

    async def stale(*args):
        state[0] = False
        return True

    swarm, _ = make(GOOD, GOOD, current=lambda: state[0], checker=stale)
    assert asyncio.run(swarm.run()) is None and swarm.invalid

    async def local_only(label, src):
        return bool(label)

    swarm, _ = make(GOOD, GOOD, GOOD, GOOD, checker=local_only)
    assert asyncio.run(swarm.run()) is None


def test_plan_limits_and_restart():
    swarm, calls = make(LEFT, LEFT, LEFT, GOOD)
    assert asyncio.run(swarm.run())
    assert (
        len(calls) == 4 and calls[-1].role == "boundary" and calls[-1].parent == "root"
    )
    swarm, calls = make(LEFT, RIGHT, GOOD, checks=2)
    assert asyncio.run(swarm.run()) is None and len(calls) == 2 and swarm.spent == 2
    for mode in ["flat", "pool", "solo"]:
        swarm, calls = make(LEFT, RIGHT, LEFT, LEFT, mode=mode)
        assert bool(asyncio.run(swarm.run())) == (mode == "pool")
        assert len(calls) == 4


def test_cycles_and_invalid_sources():
    a = "def a(x): return b(x)\ndef b(x): return a(x)"
    b = a.replace("(x)", "(y)").replace("return b(y)", "return b(y-1)")
    engine, _ = make()
    for i, src in enumerate((a, b)):
        units = extract(src, str(i), NAMES, NAMES)
        engine.add(units)
        assert closure(units, "a") == NAMES
    assert len(list(engine.candidates())) == 2
    for src in (
        "exec('no')",
        "import os\n" + GOOD,
        "def a(x=foo()): return x",
        GOOD + "\n" + GOOD,
        "def a(x): return eval(x)",
    ):
        assert not extract(src, "0", NAMES, NAMES)


def test_pruned_observer_reaches_mix_under_tight_cap():
    from src.harness.pruned import PrunedSwarm

    swarm, calls = make(LEFT, RIGHT)
    fast = PrunedSwarm(NAMES, verify, swarm.propose, calls=2, checks=6)
    assert asyncio.run(fast.run())
    assert len(calls) == 2 and fast.spent <= 6
    assert fast.events[-1]["actors"] == {"a": "node-1", "b": "node-2"}
    assert any(e.get("skipped", 0) > 0 for e in fast.events)
    original, _ = make(LEFT, RIGHT, calls=2, checks=6)
    assert asyncio.run(original.run()) is None


def test_pruned_observer_marks_only_actual_failure():
    from src.harness.pruned import PrunedSwarm

    swarm, calls = make(RIGHT, RIGHT, "def a(x): return x+1")
    fast = PrunedSwarm(NAMES, verify, swarm.propose, calls=3)
    assert asyncio.run(fast.run())
    observation = next(e for e in fast.events if e["kind"] == "observe")
    assert observation["failed"] == ["a"] and observation["good"] == []
    assert calls[-1].targets == ("a",)
