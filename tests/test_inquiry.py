import asyncio

import pytest

from src.harness.contracts import Allocation, Evidence, Unit, discover
from src.harness.inquiry import Inquiry, diagnosis, experiments, isolate
from src.harness.probes import Report, compile_laws, probe
from src.harness.recursive import Candidate

TASK = "decode(encode(x)) == x for all lists of strings."
BASE = "def encode(x):return x\ndef decode(x):return x"
BAD = BASE.replace("decode(x):return x", "decode(x):return [v.strip() for v in x]")


def evidence(s, passes=(), fails=("unit",)):
    return Evidence(Candidate("main", s, False), frozenset(passes), frozenset(fails))


def test_disagreement():
    laws = compile_laws(TASK)
    plans = experiments(laws, 0)
    assert len({p.label for p in (*plans, *experiments(laws, 1))}) == 6
    a, b, c = [p.label for p in plans]

    def outcome(p):
        return Report(frozenset(p), frozenset({a, b, c} - set(p)), ())

    rows = [outcome([a, b]), outcome([a, b]), outcome([a]), outcome([]), None]
    assert diagnosis(plans, rows) == (4, 2, plans[1])
    assert not diagnosis(plans, [None])
    assert (
        len(experiments(compile_laws("predict(X, y, Z) is batch invariant."), 1)) == 3
    )


def test_local_scope_and_fresh_input():
    async def run():
        events = []
        inquiry = Inquiry(compile_laws(TASK), probe, events)
        f = await inquiry.decide(
            evidence(BAD), [evidence(BASE), evidence(BASE)], lambda: True
        )
        assert f.targets == ("decode", "encode") and not f.reset
        assert events[0]["separated"] == 1 and len(events[0]["pool"]) == 2
        assert await inquiry.regressions(BAD, lambda: True)
        assert not await inquiry.regressions(BASE, lambda: True)
        calls = inquiry.calls
        await inquiry.regressions(BASE, lambda: True)
        assert calls == inquiry.calls and not Inquiry(inquiry.laws, probe, []).memory

    asyncio.run(run())


def test_steering():
    active = True

    async def stop(s, laws):
        nonlocal active
        active = False
        return Report(frozenset(), frozenset(law.label for law in laws), ())

    q = Inquiry(compile_laws(TASK), stop, [])
    assert not asyncio.run(q.decide(evidence(BASE), [evidence(BAD)], lambda: active))
    assert not q.memory and not q.events and q.calls == 1


def test_bad_receipt():
    async def bad(s, laws):
        return Report(frozenset(["foreign"]), frozenset(), ())

    q = Inquiry(compile_laws(TASK), bad, [])
    with pytest.raises(ValueError):
        asyncio.run(q.decide(evidence(BASE), [], lambda: True))


def test_interaction():
    yes = evidence(BASE, ["A"])
    no = evidence(BAD, [], ["A"])
    assert isolate(yes, no, {"left": yes, "right": no}).targets == ("right",)
    assert isolate(yes, no, {"left": yes, "right": yes}).targets == ()
    assert not isolate(yes, no, {"left": yes})
    assert not isolate(no, no, {"left": yes, "right": no})


def test_shared_failure_regroups_and_requires_replay():
    src = BAD + "\ndef other(x):return x"
    policy = Allocation(5, 3, 3)
    calls = []

    async def dispatch(parent, jobs):
        calls.append((parent, jobs))
        if len(calls) == 1:
            return [
                (
                    j.context["target_function"],
                    "def " + j.context["target_function"] + "(x):return list(x)",
                )
                if j.context["target_function"] != "decode"
                else None
                for j in jobs
            ]
        return [
            (
                "r" + str(len(calls)) + str(i),
                "def decode(x):return [v.strip() for v in list(x)]"
                if len(calls) == 2
                else BASE,
            )
            for i in range(len(jobs))
        ]

    async def verify(a, s):
        return Evidence(
            Candidate(a, s, len(calls) > 1),
            failed=frozenset() if len(calls) > 1 else frozenset(["unit"]),
        )

    result = asyncio.run(
        policy.solve(
            evidence(src),
            discover(src, TASK)[1],
            dispatch,
            verify,
            lambda _: 3,
            adaptive=True,
            task=TASK,
            experiment=probe,
        )
    )
    assert calls[1][0] == "main" and all(j.role == "reason" for j in calls[1][1])
    assert result and result.source == BASE
    assert any(e["kind"] == "withheld" for e in policy.events)


def test_lean_intervention():
    policy = Allocation(4, 2, 2)

    async def dispatch(parent, jobs):
        return [("p" + str(i), "wrong" + str(i)) for i in range(len(jobs))]

    async def verify(a, s):
        return Evidence(
            Candidate(a, s, "fixed" in s and "wrong0" not in s and "wrong1" in s)
        )

    r = asyncio.run(
        policy.solve(
            evidence("broken"),
            [Unit("part1", "X"), Unit("part2", "Y")],
            dispatch,
            verify,
            lambda _: 2,
            proof=True,
            adaptive=True,
            options=["fixed", "alt"],
        )
    )
    assert r and any(e["kind"] == "intervention" and e["passed"] for e in policy.events)


def test_measured_switch():
    calls = []

    async def dispatch(parent, jobs):
        calls.append(jobs)
        if len(calls) == 1:
            return [
                (
                    j.context["target_function"],
                    "def decode(x):return [v.strip() for v in x]"
                    if j.context["target_function"] == "decode"
                    else "def encode(x):return list(x)",
                )
                for j in jobs
            ]
        return [("integrate", BASE)]

    async def verify(a, s):
        return Evidence(
            Candidate(a, s, len(calls) > 1),
            failed=frozenset() if len(calls) > 1 else frozenset(["unit"]),
        )

    policy = Allocation(3, 3, 2)
    result = asyncio.run(
        policy.solve(
            evidence(BASE),
            discover(BASE, TASK)[1],
            dispatch,
            verify,
            lambda _: 3,
            adaptive=True,
            task=TASK,
            experiment=probe,
        )
    )
    assert any(e["kind"] == "switch" for e in policy.events)
    assert "strip()" not in calls[-1][0].context["draft"]
    assert (
        result is None
    )  # Returning the initial failed artifact cannot upgrade its receipt.


def test_inquiry_in_real_harness(tmp_path, monkeypatch):
    import sys

    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    start = "def encode(x):return x\ndef decode(x):return []"
    model = Model(
        original=start,
        proposals=(
            "def encode(x):return list(x)",
            "def decode(x):return []",
            "def encode(x):return list(x)",
            "def decode(x):return list(x)",
            BASE,
            BASE,
            BASE,
            BASE,
        ),
    )
    cfg = {
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy; m=runpy.run_path('answer.py'); assert m['decode'](m['encode'](['abc']))==['abc']",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "orchestration": {
            "enabled": True,
            "local_slots": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 4,
            },
        },
    }
    result = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create answer.py implementing encode and decode. Check unit.\n" + TASK
        )
    )
    trace = [e["kind"] for e in result["swarm_search"]]
    assert "contract-experiment" in trace and "contract-replan" in trace, trace
    assert any("roundtrip fails on" in str(p) for p in model.packets)
    assert result["status"] == "done"
    assert "return []" not in (tmp_path / "answer.py").read_text()


def test_parameter_contract_preserves_body():
    from src.harness.inquiry import interfaces

    task = "def score(data, samples) computes a value."
    bad = 'def score(data, rows):\n    """API."""\n    return rows + data'
    missing, fixed = interfaces(bad, task)
    assert missing == ("def score(data, samples)",)
    assert "samples" in fixed and "rows = samples" in fixed
    assert fixed.index("API.") < fixed.index("rows = samples")
    assert interfaces(fixed, task) == ((), None)
    for conflict in (
        "def score(data, rows):return samples",
        "def score(data, rows=None):return 42",
        "def score(data, rows, /):return 42",
        "def score(samples,data):return samples",
        "def score(data, **kw):return data",
    ):
        assert interfaces(conflict, task) == (missing, None)
    assert interfaces(bad, "def score(a, b=1)") == ((), None)


def test_runtime_keyword_repair(tmp_path, monkeypatch):
    import sys

    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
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
                "import runpy; assert runpy.run_path('answer.py')['score'](1,2)==3",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "orchestration": {
            "enabled": True,
            "local_slots": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 4,
            },
        },
    }
    model = Model(original="def score(data, rows): return data + rows")
    result = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create answer.py. Check unit.\ndef score(data, samples) returns their sum."
        )
    )
    assert result["status"] == "done"
    assert any(e["kind"] == "interface-mismatch" for e in result["swarm_search"])
    assert "score(data, samples)" in (tmp_path / "answer.py").read_text()
    assert not model.packets
