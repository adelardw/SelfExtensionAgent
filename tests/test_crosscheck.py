import asyncio
import json
import sys
from types import SimpleNamespace as NS

import pytest
from test_swarm_search import CodingHarness, Script, _active

from src.harness.crosscheck import boundary_edits, close, measure, panel, simple_source
from src.runtime import hitl

TASK = """Create answer.py. Check unit using public.py. No input mutation.
def spread(x) returns max(x) minus min(x).
spread(x) accepts all nonempty integer lists."""
PUBLIC = "assert spread([3,5])==2"
GOOD = "def spread(x):return max(x)-min(x)"
REF = "def spread(x):return max(a-b for a in x for b in x)"
WRONG = "def spread(x):return x[-1]-x[0]"


def test_scope_and_controls():
    spec = panel(TASK, PUBLIC)
    assert spec and spec.name == "spread" and not spec.arrays
    assert spec.examples == (([3, 5], 2),)
    assert [3, 5] not in spec.inputs
    assert 6 <= len(spec.inputs) <= 16 and [0] in spec.inputs
    for extra in (" except negative values", " if sorted.", " with a fixed size"):
        assert not panel(TASK + extra, PUBLIC)
    assert not panel(TASK, "assert spread(open('foo'))==2")
    assert not panel(TASK + "\ndef unknown(x)", PUBLIC)
    assert not panel(TASK, "")
    assert not panel(TASK, "assert spread(['a'])==3")
    assert not panel(TASK, "assert spread([3.5])==1")
    assert not panel(TASK, "assert spread([3,5])==float('nan')")
    numeric = panel(
        "def f(x)\nf(x) is translation invariant for all nonempty real vectors.",
        "np.testing.assert_allclose(f(np.array([1.,2.])),[0.,1.])",
    )
    assert numeric.arrays and [-0.2, 0.1] in numeric.inputs
    assert not close([True], [1]) and not close([1], 1)


@pytest.mark.parametrize(
    "text",
    [
        "import os\n" + GOOD,
        "def spread(x):return __import__('os')",
        "print(1)\n" + GOOD,
        "def f(x):return 2",
        "pass",
        "def spread(x):return open('x')",
    ],
)
def test_reference_never_runs_unrestricted_code(text):
    assert not simple_source(text, "spread")


def test_measure_rejects_bad_controls_and_state():
    s = NS(o=NS(ws=NS()), current=lambda: True, verification=NS(current=lambda _: True))
    spec = panel(TASK, PUBLIC)

    def run(body):
        return asyncio.run(measure(s, spec, body))

    assert run(GOOD) == run(REF)
    assert run(WRONG) != run(GOOD)
    assert run("def spread(x):return 3") is None
    assert run("def spread(x):return float('nan')") is None
    assert (
        run("count=0\ndef spread(x):\n global count\n count+=1\n return count+1")
        is None
    )
    s.current = lambda: False
    assert run(GOOD) is None


def trial(
    tmp_path,
    monkeypatch,
    proposals,
    *,
    enabled=True,
    calls=9,
    extra="",
    task=TASK,
    original=WRONG,
):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "public.py").write_text(PUBLIC + "\n")

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            x = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                x.args["path"] = "answer.py"
            return x

    model = Model(original=original, proposals=proposals)
    cfg = {
        "model": "small",
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy;spread=runpy.run_path('answer.py')['spread'];"
                + PUBLIC
                + extra,
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_policy": "recursive",
        "swarm_crosscheck": enabled,
        "bounded_build": True,
        "planning": "adaptive",
        "swarm_memory": "project",
        "orchestration": {
            "enabled": True,
            "max_nodes": 6,
            "max_depth": 2,
            "allocation": {
                "enabled": True,
                "max_model_calls": calls,
                "integration_calls": 4,
            },
        },
    }
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(engine.run(task))
    assert result["checks_passed"] == ["unit"], result["swarm_search"]
    return (tmp_path / "answer.py").read_text(), result["swarm_search"], model.packets


def test_isolated_reference_leads_to_dispute_and_verified_replacement(
    tmp_path, monkeypatch
):
    file, events, packets = trial(tmp_path, monkeypatch, (REF, GOOD))
    assert file == GOOD, events
    assert len(packets) == 2
    assert "disputed_inputs" not in packets[0] and packets[1]["disputed_inputs"]
    for raw in (WRONG, REF, GOOD):
        assert raw not in json.dumps(packets)
    assert all("draft" not in p and "reference" not in p for p in packets)
    workers = [e for e in events if e["kind"] == "branch"]
    assert (
        workers[0]["mode"] == "verify" and workers[1]["parent"] == workers[0]["actor"]
    )
    assert any(e["kind"] == "crosscheck-replace" for e in events)
    assert not any(e["kind"] == "repair-feedback" and e["won"] for e in events)


@pytest.mark.parametrize(
    "proposals,count",
    [
        ((REF, REF), 2),
        ((REF, "def spread(x):return 2"), 2),
        ((WRONG,), 1),
        (("def spread(x):return 5",), 1),
        (("bad",), 2),
        ((), 2),
    ],
)
def test_failures_and_duplicates_preserve_incumbent(
    tmp_path, monkeypatch, proposals, count
):
    file, events, packets = trial(tmp_path, monkeypatch, proposals)
    assert file == WRONG and len(packets) == count, events
    assert any(e["kind"] == "crosscheck-abstain" for e in events) == (
        len(proposals) == 2
    )


@pytest.mark.parametrize("enabled,calls", [(False, 9), (True, 4)])
def test_disabled_and_integration_reserve(tmp_path, monkeypatch, enabled, calls):
    file, _events, packets = trial(
        tmp_path, monkeypatch, (REF, GOOD), enabled=enabled, calls=calls
    )
    assert file == WRONG and not packets


def test_consensus_cannot_override_a_required_check(tmp_path, monkeypatch):
    file, events, _ = trial(
        tmp_path, monkeypatch, (REF, GOOD), extra=";assert spread([4,1])==-3"
    )
    assert file == WRONG
    assert any(e.get("reason") == "check-failed" for e in events)


def test_boundary_edit_preserves_source_and_ignores_loop_guards():
    text = """# retain documentation
def aux(α):
    while α[1] < α[2]:
        break
    return α[-1] >= α[0]  # compare
def spread(x): return aux(x)
"""
    assert list(boundary_edits(text)) == [text.replace(">=", ">")]
    assert simple_source('"""Doc."""\n' + text, "spread")
    assert not simple_source(text + GOOD, "spread")
    assert not simple_source("from .math import foo\n" + text, "spread")


@pytest.mark.parametrize(
    "vote, accept",
    [
        ("[1, 1]", True),
        ("[2,2]", False),
        ("[1,2]", False),
        ("[1]", False),
        ("[true, true]", False),
        ("[1,NaN]", False),
        ("bad", False),
    ],
)
def test_local_edit_requires_blind_confirmation(tmp_path, monkeypatch, vote, accept):
    goal = TASK.replace(
        "max(x) minus min(x)", "2 if the last item strictly exceeds the first, else 1"
    )
    draft = "def spread(x):\n    return 2 if x[-1] >= x[0] else 1  # preserve"
    verifier = "```python\ndef spread(x):return 1 + int(x[0]<x[-1])\n```"
    file, events, packets = trial(
        tmp_path, monkeypatch, (verifier, vote), task=goal, original=draft
    )
    assert file == (draft.replace(">=", ">") if accept else draft)
    assert any(e["kind"] == "crosscheck-local" and e["matches"] == 1 for e in events)
    assert packets[1]["disputed_inputs"] == [[0], [-2]]
    assert set(packets[1]) == {
        "disputed_inputs",
        "example_inputs",
        "input_type",
        "specification",
    }
    assert any(e.get("method") == "local" for e in events) == accept
    assert any(e["kind"] == "crosscheck-abstain" for e in events) != accept


def test_bad_checker_records_cause_without_source(tmp_path, monkeypatch):
    bad = "def spread(x):return 1234"
    file, events, _ = trial(tmp_path, monkeypatch, (bad,))
    assert file == WRONG
    rejects = [e for e in events if e["kind"] == "crosscheck-reject"]
    assert rejects == [
        {"kind": "crosscheck-reject", "role": "verify", "reason": "control"}
    ]


def test_expression_fallback_requires_confirmed_replacement(tmp_path, monkeypatch):
    file, events, packets = trial(
        tmp_path, monkeypatch, ("bad", "max(a-b for a in x for b in x)", GOOD)
    )
    assert file == GOOD, events
    observed = [e["selected"] for e in events if e.get("stage") == "verify"]
    assert observed == ["module", "expression"]
    assert len(packets) == 3 and packets[0] == packets[1]
    assert any(e.get("verifier") == "expression" for e in events)
    assert all(WRONG not in str(p) for p in packets)
    assert any(e.get("stage") == "turn" for e in events)


def test_expression_cannot_run_statements_or_override_with_duplicate(
    tmp_path, monkeypatch
):
    from src.harness.crosscheck import expression_module

    spec = panel(TASK, PUBLIC)
    for payload in ("x; print(x)", "2", "return 2", "x.__class__", "open(x)", "(y:=x)"):
        assert not simple_source(expression_module(TASK, spec, payload), spec.name)
    file, events, _ = trial(tmp_path, monkeypatch, ("bad", "max(x)-min(x)", GOOD))
    assert file == WRONG and any(e.get("reason") == "duplicate" for e in events)


@pytest.mark.parametrize("valid", [False, True])
def test_one_slot_controlled_sample_can_only_withhold(tmp_path, monkeypatch, valid):
    # The control is not identified in the prompt, and no solution is transmitted.
    file, events, packets = trial(
        tmp_path,
        monkeypatch,
        (json.dumps([0, 2 if valid else 8, 0, 0, 4, 2]),),
        calls=5,
    )
    assert file == WRONG
    assert len(packets) == 1
    assert set(packets[0]) == {"probe_inputs", "input_type", "specification"}
    assert packets[0]["probe_inputs"][1] == [3, 5]
    assert not any(
        e["kind"] in {"crosscheck-compare", "crosscheck-replace"} for e in events
    )
    assert any(e["kind"] == "crosscheck-sample" for e in events) == valid
    assert any(e["kind"] == "crosscheck-abstain" for e in events) == valid


def test_repeated_runtime_failure_is_not_an_import_error(tmp_path, monkeypatch):
    original = "def spread(x): return x[1]-x[0]"
    file, events, _ = trial(tmp_path, monkeypatch, (REF, GOOD), original=original)
    assert file == GOOD, events
    assert any(e["kind"] == "crosscheck-witness" and e["failed"] == 2 for e in events)


def test_policy_budget_and_permissions():
    from src.harness.action_policy import Option, Room, advise, rank

    events = []

    def record(kind, **fields):
        events.append((kind, fields))

    for room in (Room(9, 3, 200), Room(100, 0, 50), Room(100, 4, 2)):
        assert (
            rank(
                record,
                "test",
                room,
                {"child": Option(1, 10, 1, 3), "stop": Option(0.2)},
            )
            == "stop"
        )
    assert (
        rank(record, "test", Room(12, 1, 3), {"child": Option(1, 10, 1, 3)}) == "child"
    )
    assert rank(record, "test", Room(0, 0, 0), {"child": Option(1, 10, 1, 3)}) is None
    budget = NS(packet=lambda: {"remaining": 60000}, auxiliary_left=6)
    o = NS(
        policy=NS(budget=budget),
        control=NS(deadline_at=None),
        parent_reserve=20000,
        scheduler=NS(remaining=6),
    )
    s = NS(o=o, record=record)
    choice = {
        "estimated_worker_tokens": 6000,
        "width": 2,
        "pairs": 0,
        "breadth": 2,
        "gain": 0.4,
        "failed_checks": 0,
    }

    def pick(packet, tools=(), actions=(), web=False, turns=5):
        return advise(s, packet, set(tools), set(actions), choice, turns, 0, web)[0]

    assert pick({}, actions=["delegate"]) == "continue"
    assert pick({"plan": ["a", "b"]}, actions=["delegate"]) == "subswarm"
    budget.auxiliary_left = 1
    assert pick({"plan": ["a", "b"]}, actions=["delegate"]) == "delegate"
    budget.auxiliary_left = 0
    assert pick({}, actions=["delegate"]) == "continue"
    assert pick({"verified": True}, actions=["finish"]) == "stop"
    assert (
        pick({"verified": True, "missing_checks": ["hidden"]}, actions=["finish"])
        != "stop"
    )
    info = {
        "active_failure": {
            "status": "observed_failure",
            "output": "AttributeError private data",
        }
    }
    assert pick(info, ["web", "diff"]) == "recover"
    assert pick(info, ["web", "diff"], web=True) == "docs"
    assert pick(info, ["web", "diff"], web=True, turns=2) == "recover"
    assert "private data" not in repr(events)


def test_verifier_availability_is_scoped_and_can_reverse_order(tmp_path):
    from src.harness.crosscheck import Availability, strategy

    cfg = {"model": "small", "backend": "test", "swarm_memory": "project"}
    budget = NS(packet=lambda: {"remaining": 50000}, auxiliary_left=6)
    o = NS(
        harness=NS(config=cfg, swarm_graph=NS(path=tmp_path / "graph.json")),
        model=NS(),
        policy=NS(budget=budget),
        control=NS(deadline_at=None),
        scheduler=NS(remaining=6),
        parent_reserve=20000,
    )
    events = []
    s = NS(
        o=o,
        record=lambda kind, **fields: events.append(kind),
        capacity=lambda: 4,
        current=lambda: True,
        verification=NS(current=lambda _: True),
    )
    spec = panel(TASK, PUBLIC)
    history = Availability(s, spec)
    assert strategy(s, set(), spec, history) == "module"
    history.observe(s, "module", False, 500)
    history.observe(s, "expression", True, 600)
    assert strategy(s, set(), spec, Availability(s, spec)) == "expression"
    assert not Availability(s, NS(arrays=True)).stats
    cfg["model"] = "other"
    assert not Availability(s, spec).stats
    body = history.path.read_text()
    assert "small" not in body and TASK not in body
    s.current = lambda: False
    history.observe(s, "module", True, 100)
    assert history.path.read_text() == body
    cfg["swarm_routing"] = "frozen"
    assert not Availability(s, spec).path


def test_repair_budget_returns_to_parent_or_narrows():
    from src.harness.repair_policy import RepairPolicy

    o = NS(
        harness=NS(config={"model": "small"}),
        parent_reserve=8000,
        control=NS(deadline_at=None),
        scheduler=NS(remaining=6),
    )
    s = NS(
        o=o,
        proof_block=False,
        proof_prefix=None,
        failed=[],
        family="test",
        expected=None,
        record=lambda *a, **kw: None,
    )
    budget = NS(packet=lambda: {"remaining": 10999}, auxiliary_left=6, spent=0)
    o.policy = NS(budget=budget)
    jobs = [NS(role="repair"), NS(role="reason")]
    p = RepairPolicy(s)
    assert p.choose("main", NS(error="bad result"), jobs) == []
    budget.packet = lambda: {"remaining": 13000}
    assert p.choose("main", NS(error="bad result"), jobs) == jobs[:1]
    budget.packet = lambda: {"remaining": 50000}
    assert p.choose("main", NS(error="bad result"), jobs) == jobs


def test_contract_keeps_domain_constraints_without_workflow():
    from src.harness.crosscheck import specification, standalone

    assert specification(TASK).startswith(
        "def spread"
    ) and "No input mutation." in specification(TASK)
    task = (
        "Create module.py. Stable order required. Check sum using test.py.\n"
        + TASK.split("\n", 1)[1]
    )
    result = specification(task)
    assert (
        "Stable order required." in result
        and "test.py" not in result
        and "module.py" not in result
    )
    assert "Precondition" in specification("Precondition for all calls. " + task)
    assert "Use only integers." in specification(task + "\nUse only integers.")
    suffix = '\nif __name__ == "__main__":\n    print(spread([3]))'
    assert standalone(GOOD + suffix, "spread") == GOOD
    assert not standalone("import os\n" + GOOD + suffix, "spread")
    assert not standalone(GOOD + suffix + "\nelse:\n    print(1)", "spread")
    assert not standalone(GOOD + "\nprint(0)", "spread")


def test_dispute_is_bound_to_content_and_path_across_checkpoint():
    from src.coding.swarm_search import SwarmSearch, fingerprint

    o = NS(harness=NS(config={"swarm_policy": "recursive"}))
    first = SwarmSearch(o, "adaptive")
    first.path = "a.py"
    first.mark_disputed(fingerprint(WRONG))
    assert first.disputed("a.py", fingerprint(WRONG))
    restored = SwarmSearch(o, "adaptive")
    restored.restore_disputes([None, {}, "junk", *first.disputes])
    assert restored.disputes == first.disputes
    assert restored.disputed("a.py", fingerprint(WRONG))
    assert not restored.disputed("a.py", fingerprint(GOOD))
    assert not restored.disputed("b.py", fingerprint(WRONG))


def test_turn_considers_final_bounded_schema(tmp_path, monkeypatch):
    file, events, _ = trial(tmp_path, monkeypatch, (REF, REF))
    assert file == WRONG
    turns = [e for e in events if e.get("stage") == "turn"]
    assert turns and all(
        "subswarm" not in e["scores"] and "delegate" not in e["scores"] for e in turns
    )
    assert any(e["kind"] == "crosscheck-abstain" for e in events)
    assert any(e["kind"] == "graph-abstain" for e in events)


def test_each_action_can_win_without_exceeding_declared_authority():
    from src.harness.action_policy import HINTS, advise

    calls = []
    budget = NS(packet=lambda: {"remaining": 100000}, auxiliary_left=6)
    o = NS(
        policy=NS(budget=budget),
        control=NS(deadline_at=None),
        parent_reserve=20000,
        scheduler=NS(remaining=6),
    )
    s = NS(o=o, record=lambda kind, **fields: calls.append(fields))
    choice = {
        "estimated_worker_tokens": 5000,
        "width": 2,
        "breadth": 2,
        "gain": 0.4,
        "failed_checks": 0,
        "pairs": 0,
    }
    error = {"status": "observed_failure", "output": "AttributeError"}
    failure = {"active_failure": error}
    cases = {
        "continue": ({}, [], [], 0),
        "context": ({"project_guidance_files": ["README.md"]}, ["read"], [], 0),
        "recover": (failure, ["diff"], [], 1),
        "docs": (failure, ["web"], [], 1),
        "switch": (failure, ["think"], [], 2),
        "experiment": (failure, ["experiment"], [], 2),
        "verify": ({"phase": "verify", "checks": {"unit": []}}, ["check"], [], 0),
        "stop": ({"verified": True}, [], ["finish"], 0),
        "delegate": (failure, [], ["delegate"], 1),
        "subswarm": ({"plan": ["a", "b"]}, [], ["delegate"], 0),
        "tool": (
            {"active_failure": {**error, "tool": "experiment"}},
            ["make_tool", "experiment"],
            [],
            2,
        ),
        "compose": ({"pending_proposals": ["x"]}, ["read"], [], 0),
    }
    assert set(cases) == set(HINTS)
    for expected, (packet, tools, actions, stalls) in cases.items():
        name, hint = advise(
            s, packet, set(tools), set(actions), choice, 5, stalls, True
        )
        assert name == expected and hint
        assert calls[-1]["selected"] == name
        assert name == max(calls[-1]["scores"], key=calls[-1]["scores"].get)


def test_scoring_matches_exact_finite_argmax_with_reserves():
    from itertools import product

    from src.harness.action_policy import Option, Room, rank

    options = {
        "stop": Option(0.10),
        "tiny": Option(0.22, 200, 1, 1),
        "pair": Option(0.60, 1000, 2, 2),
        "full": Option(0.84, 1800, 3, 7),
    }
    for total, reserve, slots, seconds in product(
        (0, 100, 800, 2300), (0, 100, 500), (0, 1, 2, 4), (0, 1, 2, 10)
    ):
        if reserve > total:
            continue
        room = Room(total - reserve, slots, seconds)
        pick = rank(lambda *a, **kw: None, "test", room, options)
        candidate = options[pick]
        assert candidate.tokens + reserve <= total
        assert candidate.workers <= slots and candidate.seconds <= seconds
        feasible = {}
        for name, c in options.items():
            ratios = []
            for value, limit in zip(
                (c.tokens, c.workers, c.seconds),
                (room.tokens, slots, seconds),
                strict=True,
            ):
                if value > limit:
                    break
                ratios.append(value / max(limit, 1))
            else:
                feasible[name] = round(c.value - 0.26 * max(ratios), 5)
        assert feasible[pick] == max(feasible.values())
