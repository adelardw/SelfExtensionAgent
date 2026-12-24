"""Audit saved outcomes without running any generated code or calling a provider."""

import json
from pathlib import Path

import pytest

from experiments.external_plus.cases import CACHE, SOURCES

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "repair_ledger"


def read(path):
    return json.loads((ROOT / path).read_text())


def test_complete_crossed_trial_at_fixed_limits():
    plan = read("trial/manifest.json")
    assert set(plan["fresh"]).isdisjoint(plan["known"])
    assert set(plan["fresh"] + plan["known"]) == set(plan["tasks"])
    for cfg in plan["config"].values():
        previous, current = cfg["previous"].copy(), cfg["recursive"].copy()
        assert previous.pop("swarm_repair_ledger") is False
        assert current.pop("swarm_repair_ledger") is True
        assert previous == current
        for key in (
            "max_total_tokens",
            "max_cost_usd",
            "max_wall_seconds",
            "max_output_tokens",
        ):
            assert current[key] == cfg["solo"][key]
        assert (
            current["orchestration"]["allocation"]["max_model_calls"]
            == cfg["solo"]["orchestration"]["allocation"]["max_model_calls"]
        )
    rows = read("trial/scores.json")["rows"]
    assert len({(r["case"], r["model"], r["arm"]) for r in rows}) == len(rows) == 24
    for name, split in (("fresh", "fresh"), ("known", "diagnostic")):
        summary = read("report.json")[split]
        for arm, totals in summary["arms"].items():
            subset = [r for r in rows if r["arm"] == arm and r["case"] in plan[name]]
            assert totals["n"] == len(subset) == len(plan[name]) * len(plan["config"])
            assert totals["passed"] == sum(r["ok"] for r in subset)
            assert totals["full_test_pass"] == sum(r["artifact"] for r in subset)


def test_archive_rebuilt_from_receipts():
    if not all((CACHE / f"{name}.jsonl.gz").exists() for name in SOURCES):
        pytest.skip("Offline cache not prepared")
    from experiments.repair_ledger import report

    assert report.report() == read("report.json")


def test_small_and_large_inputs_detect_different_errors():
    probes = read("probes.json")
    for cases in probes.values():
        assert cases["original"]["errors"] == 0 < cases["broken"]["errors"]
    scale = read("scale.json")
    assert scale["original"] == scale["broken"] == []
    key = "pairwise-1-recursive"
    assert probes["pairwise"][key] == {"n": 255, "errors": 0}
    assert scale[key] == [65536, 131072]


def test_identical_edits_under_final_turn_failure():
    rows = read("replay.json")
    assert len(rows) == 8
    for before, after in zip(rows[::2], rows[1::2], strict=True):
        assert (before["stem"], before["digest"], before["full"]) == (
            after["stem"],
            after["digest"],
            after["full"],
        )
        assert before["public"] and after["public"]
        assert not before["receipt"] and before["status"] == "paused"
        assert (
            after["receipt"]
            and after["status"] == "done"
            and after["calls"] < before["calls"]
        )
    assert sum(r["full"] for r in rows[1::2]) == 3
    assert sum(r["overflow_test_failure"] for r in rows[1::2]) == 1


def test_composition_is_a_control_not_a_live_win():
    a, b = read("paired.json")
    assert a["proposals_from"] == b["proposals_from"] == ["main", "mind-1"]
    assert not a["ledger"] and not a["compositions"] and a["status"] == "paused"
    assert b["ledger"] and b["compositions"] == [True] and b["status"] == "done"
    assert b["verified"] == ["public"] and b["withheld"]
    for split in ("fresh", "diagnostic"):
        assert (
            "repair-composition"
            not in read("report.json")[split]["arms"]["recursive"]["events"]
        )
