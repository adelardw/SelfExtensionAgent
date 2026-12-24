from itertools import permutations
from types import SimpleNamespace as NS

import pytest
from test_branch_archive import harness, result

from src.harness.hypothesis_game import Allocation, allocate, hypotheses, potential
from src.harness.recursive import Candidate, Job


def game():
    f = harness()
    f.region = NS(old="    x = x - 2\n    if y > 0:\n        return x+y\n    return y")
    s = f.search
    s.evidence = f
    s.path = "a.py"
    f.screen("main", "start", "unit", result("a", "b", "c"))
    pair = [Job("repair", {}, "low", "repair"), Job("reason", {}, "low", "derive")]
    return (
        Allocation(),
        s,
        Candidate("main", "start", False),
        {"pair": pair, "repair": pair[:1]},
    )


def test_one_step_exhaustive_max_no_raw_data_or_plan_side_effects():
    a, s, anchor, choices = game()
    pool = hypotheses(s.path, s.evidence.region.old)
    plan = a.propose(s, anchor, choices)["pair"]
    assert plan.value == max(
        potential(choices["pair"], p, 3) for p in permutations(pool, 2)
    )
    assert len({p.line for p in plan.probes}) == 2
    assert len({p.kind for p in plan.probes}) == 2
    assert not a.pending and not a.attempts
    proposals = allocate(a, s, anchor, choices, {"repair": 1, "pair": 1})
    assert proposals["pair"] == plan
    assert all(
        "Test this hypothesis" in j.instruction
        and "x - 2" not in j.instruction
        and not j.context
        for j in choices["pair"]
    )
    a.commit(plan, s.record)
    assert not set(a.propose(s, anchor, choices)["pair"].probes) & set(plan.probes)


@pytest.mark.parametrize(
    "kind", ["overlap", "disjoint", "masked", "missing", "unstable", "regression"]
)
def test_unique_progress_only_for_comparable_peers(kind):
    a, s, anchor, choices = game()
    f = s.evidence
    plan = a.propose(s, anchor, choices)["pair"]
    a.commit(plan, s.record)
    rows = [
        Candidate("x", "one", False),
        Candidate("private" if kind == "masked" else "y", "two", False),
    ]
    f.screen("x", "one", "unit", result("b", "c"))
    if kind != "missing":
        bad = {"overlap": "bc", "regression": "d"}.get(kind, "ac")
        f.screen("y", "two", "unit", result(*bad))
    if kind == "unstable":
        f.ledger.unstable.add("unit")
    f.last = {
        "outcomes": [
            "fewer_failures",
            "regression" if kind == "regression" else "fewer_failures",
        ]
    }
    log = []
    a.settle(f, anchor, rows, lambda _, **kw: log.append(kw))
    expected = {"overlap": [0, 0], "disjoint": [1, 1], "regression": [1, 0]}.get(
        kind, [None, None]
    )
    assert [v["unique"] for v in log] == expected
    if kind == "regression":
        assert [v["bias"] for v in log] == [1, -1]
    if None in expected:
        assert not a.feedback
    assert not a.pending


def test_small_and_invalid_scopes():
    a, s, anchor, choices = game()
    s.evidence.region.old = "    return x"
    assert list(allocate(a, s, anchor, choices, {"repair": 1, "pair": 1})) == ["repair"]
    assert "pair" not in choices
    assert not hypotheses("f.py", "return (")
    assert not hypotheses("x.py", "a=1\n" * 900)
    assert not hypotheses("f.cpp", "")
    assert all(not p.line for p in hypotheses("proof.lean", ""))
    assert not a.propose(s, Candidate("private", "start", False), choices)
