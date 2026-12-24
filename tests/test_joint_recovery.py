import asyncio
import json
import sys
import time

import pytest
from test_independent_references import BAD, GOOD, ORACLE, TASK, Writer
from test_recovery_cost import router

from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.harness.joint import choose, extremes, inputs
from src.harness.references import plan
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def joint(s, *, trusted=False):
    return choose(s, {s.path: "def f(x):return x[0]"}, "integer lists", trusted=trusted)


def test_combined_admission(tmp_path):
    p = router(tmp_path)
    s = p.search
    s.router = p
    s.capacity = lambda: 8
    s.o.scheduler.remaining = 8
    s.o.policy.budget.auxiliary_left = 2
    assert joint(s) == "retain"
    assert s.events[-1]["excluded"]["reference"] == "calls"
    s.o.policy.budget.auxiliary_left = 3
    assert joint(s) == "reference"
    s.o.policy.budget.auxiliary_left = 6
    s.o.policy.budget.packet = lambda: {"remaining": 64000}
    assert joint(s) == "team"
    assert joint(s, trusted=True) == "extremes"
    s.o.control.deadline_at = time.time() + 16
    assert joint(s) == "retain"
    s.o.control.deadline_at = None
    s.o.model.reserved = 0.1
    assert joint(s) == "retain"
    s.o.model.reserved = 0.0
    s.o.policy.budget.packet = lambda: {"remaining": 12500}
    assert joint(s) == "retain"


@pytest.mark.parametrize(
    "bad",
    [
        "[[true]]",
        "[[[true]]]",
        "[[[1.2]]]",
        "[[[1,2],3]]",
        "[[[10001]]]",
        "[[[1,2,3,4,5,6,7,8,9]]]",
        "[[null]]",
        "[[NaN]]",
        '{"value":1}',
        "not json",
        '[[["evil"]]]',
    ],
)
def test_input_designer_cannot_supply_oracle_or_code(bad):
    assert not inputs(bad, "integer lists", 1, [])


def test_inputs_are_bounded_and_new():
    assert inputs(
        "[[[1]],[[2]],[[2]], [[]]]", "nonempty integer lists", 1, [([1],)]
    ) == [([2],)]
    assert not inputs("[[1e9999]]", "real numbers", 1, [])
    assert not inputs('[["x"]]', "integers", 1, [])
    assert inputs("[[1.5,2.0]]", "real numbers", 2, []) == [(1.5, 2.0)]


def test_extreme_panel_limits():
    task = "Reference: scale(x) ~= x/sqrt(1+x*x) for all real numbers."
    panel, _ = plan(task, [], [])
    more = extremes(task, panel)
    assert more and len(more) + len(panel) <= 32
    assert any(abs(c.args[0]) > 1e160 and abs(c.expected) == 1 for c in more)
    assert not extremes(task, panel * 3)
    assert not extremes(task, [])


class Designer(Writer):
    async def __call__(self, messages, schema, effort):
        if (
            _active.get() != "main"
            and "Design small counterexample" in messages[0]["content"]
        ):
            from src.coding.budget import budget_for

            with budget_for(self).reserve(100) as call:
                call.sent = True
            self.packets.append(json.loads(messages[-1]["content"]))
            return schema(content="[[[9,9,0]],[[1,2,8,2]]]")
        return await super().__call__(messages, schema, effort)


def trial(tmp_path, model, task, public, *, joint=True, calls=12):
    cfg = {
        "model": "tiny",
        "bounded_build": True,
        "checks": {
            "public": [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys;sys.path.insert(0,'.');" + public,
            ]
        },
        "required_checks": ["public"],
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "swarm_information": True,
        "swarm_recovery": True,
        "swarm_joint": joint,
        "max_turns": 6,
        "max_total_tokens": 64000,
        "planning": "adaptive",
        "max_delegates": 2,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_depth": 3,
            "max_nodes": 8,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": calls,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
    }
    return asyncio.run(CodingHarness(tmp_path, model=model, config=cfg).run(task))


@pytest.mark.parametrize("enabled,calls", [(True, 12), (True, 6), (False, 12)])
def test_isolated_design_and_repair(tmp_path, enabled, calls):
    m = Designer(BAD.replace("return len(x)", "return len(x[:])"), ORACLE, GOOD)
    r = trial(
        tmp_path,
        m,
        TASK,
        "from solution import fast,slow;assert fast([1,2])==slow([1,2])==2",
        joint=enabled,
        calls=calls,
    )
    events = r["swarm_search"]
    choices = [e["selected"] for e in events if e["kind"] == "joint-choice"]
    if not enabled:
        assert choices == []
    elif calls == 6:
        assert choices == ["retain"] and not m.packets
    else:
        assert choices == ["team", "reference", "confirm"], str(events)[:2400]
        assert any(e["kind"] == "joint-design" and e["accepted"] == 2 for e in events)
        assert all(
            "candidate_marker" not in str(packet)
            for packet in m.packets
            if "specification" in packet
        )
        assert any(e["kind"] == "joint-result" and e["disputed"] for e in events)
        assert r["status"] == "done"
        assert "set(x)" in (tmp_path / "solution.py").read_text()


def test_definition_drives_checked_repair(tmp_path):
    task = "Create solution.py. Compute f(x).\nReference: f(x) ~= x/sqrt(1+x*x) for all real numbers."
    m = Designer(
        "import math\ndef f(x):return x/math.sqrt(1+x*x)",
        "",
        "import math\ndef f(x):return x/math.hypot(1,x)",
    )
    r = trial(tmp_path, m, task, "from solution import f;assert f(0.)==0")
    events = r["swarm_search"]
    assert any(
        e["kind"] == "joint-result" and e["disputed"] and e["calls"] == 0
        for e in events
    )
    assert any(
        e["kind"] == "reference-check" and e["actor"] == "live" and not e["failed"]
        for e in events
    )
    assert r["status"] == "done"


def test_local_extremes_with_no_worker_slots(tmp_path):
    task = "Create solution.py. Compute f(x).\nReference: f(x) ~= x/sqrt(1+x*x) for all real numbers."
    m = Designer("import math\ndef f(x):\n    return x/math.sqrt(1+x*x)", "", "")
    r = trial(tmp_path, m, task, "from solution import f;assert f(0.)==0", calls=4)
    assert r["status"] == "done" and not m.packets
    assert "hypot" in (tmp_path / "solution.py").read_text()
    assert any(e.get("method") == "scaled-pair" for e in r["swarm_search"])


def test_refuse_dynamic_square_and_keep_opt_in():
    from src.harness.recovery_cost import numeric_edits

    src = "import math\ndef f(x):\n    return math.sqrt(1+x*x)"
    assert not list(numeric_edits(src, "f"))
    assert not list(numeric_edits(src.replace("x*x", "x()*x()"), "f", joint=True))
    inverse = src.replace("math.sqrt(1+x*x)", "(1-math.exp(-x))/x")
    import ast

    updated = next(numeric_edits(inverse, "f", joint=True))[1]
    result = ast.parse(updated).body[-1].body[-1].value
    assert ast.unparse(result) == "-_recovery_math.expm1(-x) / x"


def test_unavailable_is_not_a_counterexample(tmp_path):
    m = Designer(GOOD, "def fast(x): return len(set(x))", BAD)
    r = trial(
        tmp_path,
        m,
        TASK,
        "from solution import fast,slow;assert fast([1,2])==slow([1,2])==2",
        calls=6,
    )
    assert r["status"] == "done"
    assert any(
        e.get("reason") == "optional-reference-unavailable" for e in r["swarm_search"]
    )
    assert "No positive memory credit" in str(r["warnings"])
    assert "found a disagreement" not in str(r["warnings"])
