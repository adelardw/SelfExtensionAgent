"""Reconcile the fixed receipts without network access or executing saved answers."""

import json
from pathlib import Path

import pytest

from experiments.external_plus.cases import CACHE, SOURCES
from src.harness.failure_feedback import lost_predicates

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "failure_feedback"


def read(p):
    return json.loads((ROOT / p).read_text())


def test_assignment_and_budget():
    plan = read("trial/manifest.json")
    assert set(plan["known"]).isdisjoint(plan["fresh"])
    assert set(plan["known"] + plan["fresh"]) == set(plan["tasks"])
    for cfg in plan["config"].values():
        previous, current = cfg["previous"].copy(), cfg["recursive"].copy()
        assert previous.pop("swarm_failure_feedback") is False
        assert current.pop("swarm_failure_feedback") is True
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
    scores = read("trial/scores.json")["rows"]
    assert len({(r["case"], r["model"], r["arm"]) for r in scores}) == len(scores) == 36
    for name in ("known", "fresh"):
        split = read("report.json")[name]
        assert len(split["pairs"]) == len(plan[name]) * len(plan["config"])
        for arm, summary in split["arms"].items():
            subset = [r for r in scores if r["case"] in plan[name] and r["arm"] == arm]
            assert summary["n"] == len(subset)
            assert summary["passed"] == sum(r["ok"] for r in subset)
            assert summary["public_false_positive"] == sum(
                r["public"] and not r["artifact"] for r in subset
            )


def test_diagnostic_replay_kept_separate():
    run = read("diagnostics/adjusted-0-recursive.json")
    raw = [e for e in run["events"] if e["kind"] == "preview"]
    for row, event in zip(read("replay.json"), raw[:2], strict=True):
        assert (row["actor"], row["digest"]) == (event["actor"], event["digest"])
        assert row["public"][0] == event["ok"]
        assert len(row["public"]) <= 4
        assert not any(row["public"][:-1])


def test_rebuild_trial_and_check_posthoc_flag():
    if not all((CACHE / f"{name}.jsonl.gz").exists() for name in SOURCES):
        pytest.skip("Offline cache not prepared")
    from experiments.failure_feedback import report, run

    summary = report.report()
    assert summary == read("report.json")
    for split in ("known", "fresh"):
        steps = summary[split]["arms"]["recursive"]["contributions"]
        assert all(not e["verified"] or e["delivered"] for e in steps)
        assert sum(e["delivered"] for e in steps) == 1
        assert sum(e["verified"] for e in steps) == int(split == "fresh")
    # A good proposal that was not actually delivered cannot earn credit.
    raw = read("trial/length-0-recursive.json")
    edited = dict(raw, ok=True, answer=raw["answer"] + " ")
    assert not any(e["verified"] for e in report.contributions([edited]))
    with run.study():
        _, original, broken, _ = run.KNOWN["longest"].parts()
    # A branch was lost in this receipt despite a green public check.
    trial = read("trial/longest-0-recursive.json")
    assert trial["public"] and not read("graphs.json")["longest-0-recursive"]["ok"]
    assert lost_predicates(broken, trial["answer"]) > 0
    assert lost_predicates(broken, original) == 0


def test_paired_integration_replays():
    rows = read("integration.json")
    assert len(rows) == 6
    for old, new in zip(rows[::2], rows[1::2], strict=True):
        assert old["feedback"] is False and new["feedback"] is True
        assert old["digest"] == new["digest"]
        assert old["first_pass"] == new["first_pass"]
        assert not old["ablations"] and not old["withheld"]
        assert new["withheld"] and new["done"]
        if new["case"] == "adjusted":
            assert new["ablations"] == [True]
            assert not old["changed"]
            baseline = next(
                row for row in read("replay.json") if row["digest"] == new["digest"]
            )
            assert new["full"] == baseline["full_selected"]
        else:
            assert new["risk"] and not new["full"] and old["done"]
