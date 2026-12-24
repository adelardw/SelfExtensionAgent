import asyncio
import sys
import time
from types import SimpleNamespace as NS

import pytest
from test_independent_references import Writer
from test_project_probes import Writer as ProjectWriter
from test_repair_routing import fake
from test_swarm_search import Script, run

from src.coding.harness import CodingHarness
from src.harness.action_policy import Room
from src.harness.recovery_cost import Quote, choose, numeric_edits
from src.harness.recursive import Candidate, Job
from src.harness.repair_policy import RepairPolicy
from src.harness.verification import eligible
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


@pytest.mark.parametrize(
    "room,dollars,why",
    [
        (Room(9, 1, 123), 1, "tokens"),
        (Room(10, 0, 123), 1, "calls"),
        (Room(10, 1, 5), 1, "seconds"),
        (Room(10, 1, 6), 0.09, "usd"),
    ],
)
def test_exclude_before_ranking(room, dollars, why):
    log = []
    assert (
        choose(
            lambda k, **kw: log.append(kw),
            room,
            dollars,
            {"repair": 1},
            {"repair": Quote(10, 1, 6, 0.1)},
            stage="wave",
        )
        == "return"
    )
    assert log[-1]["excluded"] == {"repair": why}


def router(tmp_path):
    s = fake(tmp_path).search
    s.project = None
    s.task = "Compute the quantity."
    s.o.harness.config.update(swarm_recovery=True, max_cost_usd=0.1)
    s.o.model = NS(cost=0.0, reserved=0.0)
    s.o.parent_usd = 0.01
    s.o.policy.budget.aux_calls = 0
    return RepairPolicy(s)


def test_select_pair_single_and_preserve_reserves(tmp_path):
    p = router(tmp_path)
    anchor = Candidate("main", "bad", False, "mismatch")
    jobs = [Job("repair", {"draft": "a"}, "low", ""), Job("reason", {}, "low", "")]
    assert len(p.choose("main", anchor, jobs)) == 2
    p.search.o.policy.budget.auxiliary_left = 1
    assert len(p.choose("main", anchor, jobs)) == 1
    p.search.o.model.reserved = 0.09
    assert p.choose("main", anchor, jobs) == []
    assert set(p.search.events[-1]["excluded"].values()) == {"usd", "calls"}
    p.search.o.model.reserved = 0.0
    p.search.o.control.deadline_at = time.time() + 12
    assert not p.choose("main", anchor, jobs)


def test_action_cost_and_stall_feedback(tmp_path):
    p = router(tmp_path)
    a = Candidate("main", "bad", False, "TypeError")
    fix = Job("repair", {"draft": "bad"}, "low", "")
    assert p.choose("main", a, [fix]) == [fix]
    p.search.o.policy.budget.spent += 5100
    p.search.o.policy.budget.aux_calls += 1
    p.wave_result([Candidate("n", "bad2", False, "TypeError")])
    assert p.search.events[-1]["tokens"] == 5100
    assert p.recovery.price("types", "repair", [fix]).tokens > 3000
    assert p.choose("n", a, [fix])[0].role == "reason"
    p.wave_result([None])
    assert p.choose("main", a, [fix]) == []
    assert len(p.attempts) == 1
    assert not any("bad" in str(e) for e in p.search.events)


def test_legacy_and_disputed_feedback(tmp_path):
    p = router(tmp_path)
    s = p.search
    s.project = NS(disputed=True)
    assert not eligible(s, "a", "hash")
    s.project = None
    for extra in [
        {"swarm_recovery": False},
        {"swarm_routing": "frozen"},
        {"swarm_actions": False},
    ]:
        previous = s.o.harness.config.copy()
        s.o.harness.config.update(extra)
        assert not RepairPolicy(s).recovery
        s.o.harness.config = previous


@pytest.mark.parametrize(
    "expr,method",
    [
        ("math.log(1+x)", "log1p"),
        ("math.exp(x)-1", "expm1"),
        ("sum(x)+sum(y)", "joint-sum"),
        ("math.sqrt(sum(t*t for t in x))", "scaled-norm"),
        ("sum(t for t in x)", "compensated-sum"),
    ],
)
def test_stable_edits_preserve_sibling_and_encoding(expr, method):
    src = f'import math\ndef f(x,y):\n    """测试"""\n    return {expr} # keep\ndef g(z):return z\n'
    key, patched = next(numeric_edits(src, "f"))
    assert key == method and patched.endswith(" # keep\ndef g(z):return z\n")
    compile(patched, "f", "exec")


@pytest.mark.parametrize(
    "bad",
    [
        "def f(x,sum):\n    return sum(x)",
        "def f(x): return sum(x)",
        "def f(x):\n    def v():return sum(x)\n    return v()",
        "class f:pass",
        "@decorate\ndef f(x):\n    return sum(x)",
    ],
)
def test_decline_ambiguous_edits(bad):
    assert not list(numeric_edits(bad, "f"))


def execute(tmp_path, model, task, public, *, calls=12):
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
        "planning": "adaptive",
        "max_turns": 6,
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


@pytest.mark.parametrize("calls", [4, 12])
def test_local_works_without_auxiliary_budget_and_rechecks(tmp_path, calls):
    src = "import math\ndef f(x):\n    return math.sqrt(sum(v*v for v in x))\n"
    model = Writer(src, "", "")
    r = execute(
        tmp_path,
        model,
        "Create solution.py. Implement f.\nf(x) returns the Euclidean norm for all nonempty real vectors.",
        "from solution import f;assert f([3.,4.])==5.",
        calls=calls,
    )
    assert not model.packets
    assert r["status"] == "done", str(r.get("swarm_search"))[:700]
    assert "hypot" in (tmp_path / "solution.py").read_text()
    log = r["swarm_search"]
    assert any(
        e["kind"] == "recovery-result" and e["calls"] == 0 and e["passed"] for e in log
    )
    assert any(
        e["kind"] == "reference-check" and e["actor"] == "live" and not e["failed"]
        for e in log
    )


def test_multifile_checks_and_context(tmp_path):
    model = ProjectWriter()
    r = execute(
        tmp_path,
        model,
        "Create alpha.py and beta.py. Implement step and undo respectively. Run public.\nundo(step(x)) == x for all integers.",
        "from alpha import step; from beta import undo; assert undo(step(1))==1",
    )
    assert r["status"] == "done" and len(model.packets) == 1, str(r["swarm_search"])[
        :800
    ]
    assert any(
        e["kind"] == "recovery-result" and e["passed"] for e in r["swarm_search"]
    )
    assert "failure" in model.packets[0]
    assert (tmp_path / "beta.py").read_text().strip() == "def undo(x): return x-1"


def test_repair_then_change_method_in_harness(tmp_path):
    model = Script(original="TypeError", proposals=["TypeError", "pass2"])
    _, r = run(tmp_path, model, swarm_policy="recursive", swarm_recovery=True)
    assert r["status"] == "done", str(r["swarm_search"])[:950]
    assert [
        e["selected"] for e in r["swarm_search"] if e["kind"] == "recovery-choice"
    ] == ["repair", "independent"]
    assert "draft" in model.packets[0] and "draft" not in model.packets[1]


def test_decomposition_prices_and_accounting(tmp_path):
    p = router(tmp_path)
    p.category = "logic"
    assert p.components()
    p.recovery.start("components", p.category)
    p.search.o.policy.budget.spent += 6400
    p.recovery.finish([Candidate("test", "result", True)])
    assert p.attempts[-1].tokens == 6400
    p.search.o.policy.budget.auxiliary_left = 1
    assert not p.components()
    assert p.search.events[-1]["excluded"]["components"] == "calls"


def test_method_switch_respects_single_slot_and_observed_error(tmp_path):
    p = router(tmp_path)
    p.search.project = NS(
        multi=True, references=NS(failures_by_actor={"n": ((), True)})
    )
    a = Candidate("n", "a", False, "Shared mismatch")
    job = Job("repair", {"draft": "a"}, "low", "")
    choice = p.choose("main", a, [job])
    assert len(choice) == 1 and choice[0].role == "reason"
    assert "sibling" in choice[0].instruction and "draft" not in choice[0].context
    p.wave_result([None])
    assert not p.attempts
    assert (
        p.choose("main", Candidate("n", "a", False, "Check an earlier module."), [job])
        == []
    )


def test_new_recovery_uses_historical_price(tmp_path):
    p = router(tmp_path)
    p.search.checks = ["one"]
    a = Candidate("main", "bad", False, "Missing")
    jobs = [Job("repair", {"draft": "bad"}, "low", ""), Job("reason", {}, "low", "")]
    assert p.choose("main", a, jobs) == [jobs[0]]
    p.recovery.active = None
    p.table[p.key("logic")] = {"repair": [8, 6, 190000]}
    assert p.choose("main", a, jobs) == [jobs[1]]


def test_local_denies_starred_or_prebound_alias():
    assert not list(numeric_edits("def f(x):\n    return sum(*x)", "f"))
    assert not list(
        numeric_edits("def f(x):\n    return sum(x)+_recovery_math.pi", "f")
    )


def test_component_wave_reprices_and_respects_pending_reference(tmp_path):
    p = router(tmp_path)
    r = p.recovery
    refs = NS(pending=True, attempted=False)
    p.search.project = NS(references=refs)
    jobs = [Job("implement", {"draft": "x"}, "low", "")] * 2
    assert r.component_wave(jobs)
    first = p.search.events[-1]["costs"]["components"]
    assert first["calls"] == 3
    refs.attempted = True
    assert r.component_wave(jobs)
    second = p.search.events[-1]["costs"]["components"]
    assert second["calls"] == 2 and second["tokens"] < first["tokens"]
    p.search.o.policy.budget.auxiliary_left = 1
    assert not r.component_wave(jobs)
    refs.attempted = False
    assert r.component_wave(jobs[:1])
    p.search.o.model.reserved = 0.09
    assert not r.component_wave(jobs[:1])
    assert p.search.events[-1]["excluded"]["components"] == "usd"


def test_rejected_component_wave_never_dispatched():
    from test_contract_swarm import ROOT, Allocation, Evidence, discover

    def unexpected(*args):
        pytest.fail("unpriced dispatch")

    policy = Allocation(3, 3, 2)
    result = asyncio.run(
        policy.solve(
            Evidence(Candidate("main", ROOT, False)),
            discover(ROOT, "")[1],
            unexpected,
            unexpected,
            lambda _: 3,
            admit_wave=lambda batch: False,
        )
    )
    assert result is None and policy.left == 3
    assert policy.events[-1]["reason"] == "wave-cost"


def test_missing_sibling_defers_until_project_can_be_checked(tmp_path):
    model = ProjectWriter()
    result = execute(
        tmp_path,
        model,
        "Create alpha.py and beta.py. Implement step and undo respectively. Run public.",
        "from alpha import step; from beta import undo; assert undo(step(-1))==-1",
    )
    assert any(e.get("reason") == "missing-modules" for e in result["swarm_search"])
    assert result["status"] == "done"
    assert len(model.packets) == 1 and "undo" in model.packets[0]["draft"]


def test_deferred_check_never_swallows_security_violation():
    from src.coding.swarm_search import SwarmSearch
    from src.security.sensitive import SecurityViolation

    def denied(_):
        raise SecurityViolation("denied")

    s = NS(batch_targets=("a.py", "b.py"), o=NS(ws=NS(path=denied)))
    with pytest.raises(SecurityViolation):
        SwarmSearch.batch_ready(s, "b.py")
