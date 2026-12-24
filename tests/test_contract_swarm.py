import asyncio
import sys

import pytest

from src.harness.contracts import (
    Allocation,
    Evidence,
    assemble,
    discover,
    goals,
    local_proof,
)
from src.harness.recursive import Candidate

ROOT = "def f(x): return 0\ndef g(x): return 0\n"


def test_discovery():
    _, units = discover("def f(x): return g(x)\ndef g(x): return 0", "")
    assert units[0].name == "g" and units[1].needs == ("g",)
    assert discover("def f(x):return g(x)\ndef g(x):return f(x)", "") is None
    assert discover("broken", "def f(a=evil()) def g(x)") is None
    source, units = discover("", "def f(x) and def g(x)")
    assert len(units) == 2 and "NotImplementedError" in source
    assert goals("theorem target (x : Nat) : (A ∧ B) ∧ C ∧ D := by") == (
        "(A ∧ B)",
        "C",
        "D",
    )
    assert not goals("theorem t (p q : Prop) : p → q ∧ p := by")
    assert "eval" not in local_proof(["abc", "xyz"], "theorem t; eval abc")
    assert assemble(["exact h", ""]) == ""


def test_merge():
    policy = Allocation(3, 3, 2)

    async def dispatch(parent, jobs):
        assert len(jobs) == 2
        return [(name, f"def {name}(x): return 1") for name in ("f", "g")]

    async def verify(actor, text):
        return Evidence(Candidate(actor, text, text.count("return 1") == 2))

    ans = asyncio.run(
        policy.solve(
            Evidence(Candidate("main", ROOT, False)),
            discover(ROOT, "")[1],
            dispatch,
            verify,
            lambda _: 3,
        )
    )
    assert ans.passed and policy.left == 1
    assert policy.events[-1]["actors"] == ["f", "g"]


def test_no_regression_and_reserve():
    policy = Allocation(3, 3, 2)
    log = []

    async def dispatch(parent, jobs):
        log.append((parent, jobs))
        assert len(jobs) == 1
        return [(str(len(log)), f"def g(x): return {len(log)}")]

    async def verify(actor, text):
        return Evidence(
            Candidate(actor, text, False), frozenset(["g"]), frozenset(["f"])
        )

    initial = Evidence(
        Candidate("main", ROOT, False), frozenset(["f"]), frozenset(["g"])
    )
    assert (
        asyncio.run(
            policy.solve(initial, discover(ROOT, "")[1], dispatch, verify, lambda _: 3)
        )
        is None
    )
    assert (
        len(log) == 3
        and log[-1][0] == "main"
        and log[-1][1][0].context["draft"] == ROOT
    )
    assert log[1][0] == "1" and policy.left == 0


@pytest.mark.parametrize("bad", [False, True])
def test_abort(bad):
    active = True

    async def dispatch(parent, jobs):
        nonlocal active
        active = bad
        return [("a", "def f(x):return 2"), ("b", "def g(x):return 2")]

    async def verify(actor, text):
        return Evidence(Candidate(actor, "changed", True))

    def run():
        return asyncio.run(
            Allocation(3, 3, 2).solve(
                Evidence(Candidate("main", ROOT, False)),
                discover(ROOT, "")[1],
                dispatch,
                verify,
                lambda _: 2,
                lambda: active,
            )
        )

    if bad:
        with pytest.raises(ValueError):
            run()
    else:
        assert run() is None


def test_application(tmp_path, monkeypatch):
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
                "import runpy; a=runpy.run_path('answer.py'); assert a['f'](2)==2 and a['g'](4)==4",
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
    model = Model(original=ROOT, proposals=("def f(x):return x", "def g(x):return x"))
    result = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create answer.py implementing f and g. Check unit."
        )
    )
    assert result["status"] == "done" and result["checks_passed"] == ["unit"]
    assert any(e["kind"] == "contract-assemble" for e in result["swarm_search"])


def test_module_imports_and_annotation_preservation():
    from src.harness.contracts import graft

    source = (
        "import math as m\ndef f(x: float) -> float: return 0\ndef g(x): return f(x)"
    )
    p = graft(source, "def f(x): return m.sqrt(x)", "f")
    assert "def f(x: float) -> float:" in p and "m.sqrt" in p
    assert graft(source, "def f(x):\n import math as m\n return m.ceil(x)", "f")
    assert (
        graft(source, "def f(x):\n import random as m\n return m.random()", "f") is None
    )
    assert graft(source, "def f(y): return y", "f") is None
    assert graft(source, "def f(x): return g(x, 2)", "f") is None


def test_materialize_only_consumed_membership():
    from src.harness.contracts import materialize_once

    source = "def keep(keys, items): return [x for x in items if x in keys]"
    assert "keys = tuple(keys)" in materialize_once(
        source, "keys is a single-pass iterable"
    )
    assert materialize_once(source, "keys supports membership") is None
    assert (
        materialize_once(
            source.replace("x in keys", "x in keys and x in keys"),
            "keys is a single-pass iterable",
        )
        is None
    )


def test_component_repairs_keep_the_verified_peer(tmp_path, monkeypatch):
    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            if _active.get() == "main" and self.n == 2:
                from src.coding.budget import budget_for

                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                self.n += 1
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "double"}}
                )
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "mathops.py"
            if _active.get() == "main" and self.n == 2:
                action.args["name"] = "sqrt"
            return action

    cfg = {
        "checks": {
            name: [
                sys.executable,
                "-I",
                "-c",
                "import runpy; a=runpy.run_path('mathops.py'); assert a["
                + repr(name)
                + "](4)=="
                + str(v),
            ]
            for name, v in (("sqrt", 2), ("double", 8))
        },
        "required_checks": ["sqrt", "double"],
        "max_turns": 6,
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
    model = Model(
        original="import math as m\ndef sqrt(x: float) -> float: return 0\ndef double(x): return x*2",
        proposals=("def sqrt(x):return m.sqrt(x)\ndef double(x):return 0",),
    )
    result = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create mathops.py implementing sqrt and double. Check both."
        )
    )
    assert result["status"] == "done" and set(result["checks_passed"]) == {
        "double",
        "sqrt",
    }
    assert len(model.packets) == 1 and model.packets[0]["target_function"] == "sqrt"
    assert model.packets[0]["possible_issues"]["retain"] == ["double"]
    assert "def double(x): return x*2" in (tmp_path / "mathops.py").read_text()
