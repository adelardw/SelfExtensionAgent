import asyncio
import sys
from types import SimpleNamespace as NS

import pytest
from test_crosscheck import GOOD, PUBLIC, TASK
from test_repair_routing import fake
from test_swarm_search import CodingHarness, Script, _active

from src.harness import stress
from src.harness.crosscheck import panel
from src.harness.methods import induction
from src.harness.repair_policy import RepairPolicy
from src.harness.verification import eligible
from src.runtime import hitl

LINEAR = TASK.replace("minus min(x).", "minus min(x). Linear time.")
NUMERIC = "def f(x) returns a NumPy vector. Weights sum to 1.\nf(x) accepts all nonempty real vectors."
SLOW = "def spread(x):\n v=0\n for a in x:\n  for b in x:\n   v=max(v,a-b)\n return v\n"


def test_scope_and_boundaries():
    assert not stress.plan(TASK)
    assert not stress.plan(NUMERIC + " if sorted")
    assert not stress.plan(NUMERIC + "\ndef g(z)")
    assert not stress.plan(NUMERIC.replace("vector.", "vector or NaN."))
    assert not stress.plan(NUMERIC.replace("1.", "1.5.")).mass
    assert stress.plan(NUMERIC).mass
    spec = panel(LINEAR, PUBLIC)
    larger = stress.extend(spec)
    assert len(larger.inputs) > len(spec.inputs)
    assert len(set(map(tuple, larger.cases))) == len(larger.cases)
    assert not any(x in larger.inputs for x, _ in spec.examples)
    assert induction("(x : List Nat) : x = x").startswith("induction x ")
    assert not induction("(x; sorry : List Nat) : False")
    assert not induction("(x : Nat) : x = x")
    assert not induction("(sorry : List Nat) : True")


@pytest.mark.parametrize(
    "result",
    [
        '[["mass",0]]',
        '[["growth",true]]',
        '[["growth",3]]',
        '[["growth",0],["growth",0]]',
        '[["growth",-1]]',
        "null",
        "[{}]",
    ],
)
def test_untrusted_output(result):
    assert stress.parse(result, stress.plan(LINEAR)) is None


def test_local_cost_probe():
    def check(code):
        return asyncio.run(stress.challenge(NS(), stress.plan(LINEAR), code))

    assert check(GOOD) == ()
    assert ("growth", 0) in check(SLOW)
    assert check("wrong source") is None
    assert check("print('[]')\n" + GOOD) is None


def test_numeric_probe():
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")

    def check(source):
        return asyncio.run(
            stress.challenge(
                NS(prepare_probe_dependencies=copy_deps),
                stress.plan(NUMERIC),
                "import numpy as np\ndef f(x):return " + source,
            )
        )

    assert check("np.full(len(x),1/len(x))") == ()
    assert ("nonfinite", 0) in check("np.log(np.exp(x))")
    assert ("mass", 0) in check("np.ones(len(x))")


def test_budget_replan_and_memory_veto(tmp_path):
    s = fake(tmp_path).search
    assert stress.route(s, ()) == "reference"
    s.capacity = lambda: 1
    assert stress.route(s, ()) == "blind"
    assert stress.route(s, (("growth", 0),)) == "redesign"
    s.o.control.deadline_at = 1
    assert stress.route(s, (("precision", 1),)) == "retain"
    s.disputed = lambda *_: True
    assert not eligible(s, "a.py", "sha")


def test_stalled_fix_switches_to_independent(tmp_path):
    s = fake(tmp_path).search
    s.stress = True
    p = RepairPolicy(s)
    jobs = [NS(role="repair"), NS(role="reason")]
    anchor = NS(checks=0, error="AttributeError", passed=False)
    assert p.choose("main", anchor, jobs) == jobs[:1]
    p.wave_result([anchor])
    assert p.choose("main", anchor, jobs) == jobs[1:]
    assert p.recent == {"AttributeError": {"repair"}}
    p.wave_result([NS(checks=1, error="AttributeError", passed=False)])
    assert p.recent == {"AttributeError": {"repair"}}


@pytest.mark.parametrize(
    "proposal,accepted",
    [(GOOD, True), (SLOW + "\n", False), ("def spread(x): return x[-1]-x[0]", False)],
)
def test_end_to_end_preserve_paid_for_checks(tmp_path, monkeypatch, proposal, accepted):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "public.py").write_text(PUBLIC + "\n")

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            item = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                item.args["path"] = "answer.py"
            return item

    model = Model(original=SLOW, proposals=(proposal,))
    engine = CodingHarness(
        tmp_path,
        model=model,
        config={
            "model": "tiny",
            "checks": {
                "unit": [
                    sys.executable,
                    "-I",
                    "-c",
                    "import runpy;spread=runpy.run_path('answer.py')['spread'];"
                    + PUBLIC,
                ]
            },
            "required_checks": ["unit"],
            "max_turns": 5,
            "swarm_policy": "recursive",
            "swarm_stress": True,
            "bounded_build": True,
            "planning": "adaptive",
            "swarm_memory": "project",
            "orchestration": {
                "enabled": True,
                "max_nodes": 6,
                "max_depth": 2,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 12,
                    "integration_calls": 4,
                },
            },
        },
    )
    result = asyncio.run(engine.run(LINEAR))
    assert result["checks_passed"] == ["unit"], result["swarm_search"]
    assert (tmp_path / "answer.py").read_text() == (GOOD if accepted else SLOW)
    assert len(model.packets) == 1
    assert "observed_risk" in model.packets[0]
    assert "draft" not in model.packets[0]
    assert any(e["kind"] == "crosscheck-abstain" for e in result["swarm_search"])
    assert not any(e.get("won") for e in result["swarm_search"])
