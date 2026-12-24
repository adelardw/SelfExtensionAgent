"""Small offline regression tests for the study's diagnostics."""

import asyncio
from fractions import Fraction

import pytest

from experiments.swarm_mechanisms.credit import shapley
from experiments.swarm_mechanisms.diagnostics import first_repair, reserve_trace
from experiments.swarm_mechanisms.repair import search, tactics, typo


def test_complements_and_dummy():
    values = [int(m & 3 == 3) for m in range(8)]
    assert shapley(values) == [Fraction(1, 2), Fraction(1, 2), 0]
    assert shapley([0, 1, 1, 1]) == [Fraction(1, 2), Fraction(1, 2)]
    with pytest.raises(ValueError):
        shapley([0, 1, 0])


def test_repair_uses_correct_line_and_no_diagnostic_text():
    source = "  intro h\n  use t\n"
    text = "./Final.lean:52:3: error: unknown tactic\ninsert bogus diagnostic"
    assert list(tactics(source, text, 50)) == [
        ("witness-constructor", "  intro h\n  refine ⟨t, ?_⟩\n")
    ]
    assert not list(tactics(source, text, 51))
    assert not list(tactics(source, "./Final.lean:52:1: error: no such field", 50))


def test_name_fix_is_local_and_byte_aware():
    hint = "NameError: name 'fo' is not defined. Did you mean: 'foo'?"
    good = "def f():\n    foo = 1\n    return 'λ', fo\n"
    assert list(typo(good, hint)) == [
        ("name-suggestion", good.replace(", fo", ", foo"))
    ]
    for wrong in (
        "return fo",
        "def f():\n    return fo, fo",
        good.replace("foo =", "aa ="),
    ):
        assert not list(typo(wrong, hint))


def test_unknown_check_and_limits():
    async def verify(code):
        return {"ok": False, "output": "Final.lean:1:3: error: unknown tactic"}

    async def missing(code):
        return {"ok": None}

    assert asyncio.run(search("  use t", verify, lean_offset=0, max_checks=0)) == (
        None,
        [{"path": [], "pass": False}],
    )
    candidate, trace = asyncio.run(search("  use t", verify, lean_offset=0))
    assert candidate is None and len(trace) == 2
    with pytest.raises(RuntimeError):
        asyncio.run(search("  use t", missing, lean_offset=0))


def test_shared_call_floor():
    cfg = {
        "max_total_tokens": 64000,
        "orchestration": {"allocation": {"max_model_calls": 16}},
    }
    assert reserve_trace(cfg, 8)["tail"] == 4
    assert reserve_trace(cfg, 1)["tail"] == 1


def test_packet_ablation_rejects_mismatched_results():
    ask = {"kind": "ask"}
    repair = {
        "kind": "ask",
        "role": "repair",
        "targets": ["f"],
        "units": {"f": "v2"},
        "bytes": 91,
    }
    events = [
        ask,
        ask,
        {"kind": "observe"},
        repair,
        {"kind": "verify", "check": "f", "bindings": {"f": "v1"}, "ok": True},
    ]
    assert not first_repair({"events": events})["checked"]
    events[4]["bindings"]["f"] = "v2"
    assert first_repair({"events": events})["accepted"]


def test_saved_trajectories_and_grades():
    from experiments.swarm_mechanisms.trace import explain
    from experiments.swarm_mechanisms.verify import (
        audit_lean,
        audit_live,
        audit_offline,
        read,
    )

    totals = audit_live()
    audit_offline()
    audit_lean()
    assert sum(t["n"] for t in totals.values()) == 24
    for name in read("committed.json"):
        assert "токенов" in explain(name.removesuffix(".json"))
    assert "mind-3 → mind-4" in explain("0-requests-adaptive")
    with pytest.raises(ValueError):
        explain("../manifest")
