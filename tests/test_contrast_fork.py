"""Independent checks for the prospective Exercism repair comparison."""

import itertools
from collections import Counter
from pathlib import Path

import pytest

from experiments.contrast_fork import accounting, report


def test_exact_tail_matches_enumeration():
    for blocks in ([0], [1, 0, -1, 4], [4, -2, 1, 1, 2, 0], [2] * 8):
        observed = abs(sum(blocks))
        tail = sum(
            abs(sum(x * s for x, s in zip(blocks, signs, strict=True))) >= observed
            for signs in itertools.product((-1, 1), repeat=len(blocks))
        )
        assert report.flip(blocks) == tail / 2 ** len(blocks)
    with pytest.raises(ValueError):
        report.flip([])


def test_equal_exercise_weight_even_with_two_eligible_models():
    v = report.contrast({"x": [1, 1], "y": [-1] * 4})
    assert v["pp"] == 0
    assert v["ci_pp"] == [-100, 100]
    assert v["p"] == 1
    assert v["tasks"] == 2
    with pytest.raises(ValueError):
        report.contrast({"x": [1, 0, 1]})


def test_a_tied_endpoint_prevents_robust_claim():
    data = {
        (str(k), m, a, r): {"strict": int(a == "F" and m == "m3")}
        for k in range(10)
        for m in report.MODELS
        for a in report.ARMS
        for r in ("1", "2")
    }
    tests = report.compare_all(data)
    assert tests["FA"]["p"] < 0.05
    assert not tests["FA"]["robust"]
    assert tests["FE"]["holm"] == 4 * tests["FE"]["p"]


def test_reconcile_only_provable_local_refusals():
    path = Path("trial.json")
    u = {"cost": 0.001, "calls": 1, "failed_requests": 0, "cost_estimated": False}
    v = {
        "usage": u,
        "actors": ["mind-1", "main"],
        "packets": [{"actor": "mind-1"}],
        "status": "paused",
        "stop": "budget_or_provider",
        "problems": [["main", "BudgetExceeded", None]],
    }
    assert accounting.closed_debit(path, v) == 1_000_000
    for changes in ({"failed_requests": 1}, {"calls": 0}, {"cost_estimated": True}):
        assert (
            accounting.closed_debit(path, v | {"usage": u | changes})
            == accounting.RESERVE
        )
    for changes in ({"problems": []}, {"packets": []}, {"status": "done"}):
        assert accounting.closed_debit(path, v | changes) == accounting.RESERVE
    with pytest.raises(ValueError):
        accounting.closed_debit(path, v | {"usage": u | {"cost": 0.006}})


def test_outcome_and_provenance_by_independent_scan():
    root = report.HERE
    stored = report.read(root / "report.json")
    gen, data = report.rows()
    assert report.render(data) == (root / "assignments.csv").read_bytes()
    assert len(data) == 840 and len({key[0] for key in data}) == 50
    assert gen["requests"] == 142
    grades = report.read(root / "grades.json")
    hits = Counter()
    for (k, m, a, r), v in data.items():
        row = report.read(root / "runs" / f"{k}-{m}-{a}{r}.json")
        if row["status"] == "interrupted":
            assert v["strict"] == 0 and v["debit"] == accounting.RESERVE
            continue
        u = row["usage"]
        final = grades[k].get(row["final"])
        success = (
            row["status"] == "done"
            and row["public"]
            and final
            and final["status"] == ["checked", "checked"]
            and all(final["public"] + final["held"])
            and row["peak"] <= 1
            and len(row["actors"]) <= 6
            and u["calls"] <= 6
            and u["cost"] <= 0.005
            and u["tokens"] <= 32000
            and row["seconds"] <= 105
        )
        assert v["strict"] == bool(success)
        hits[a] += int(bool(success))
    assert hits == Counter(
        {a: x["strict"] for a, x in stored["summary"]["all"].items()}
    )
    assert stored == report.report()


def test_plan_detects_configuration_change():
    p = report.read(report.HERE / "plan.json")
    screen = report.read(report.HERE / "screen.json")
    report.check_design(p, screen)
    p["config"]["q9"]["F"]["max_total_tokens"] += 1
    with pytest.raises(ValueError, match="policy"):
        report.check_design(p, screen)


def test_selection_bound_preserves_missing_data():
    from experiments.contrast.availability import decompose

    out = decompose([("I", "F", 1, 1, 0), ("I", "F", 1, 0, 0), ("I", "A", 0, 0, 1)])
    assert out["all"]["missed"] == 1
    assert out["all"]["interrupted"] == 1
    assert out["all"]["none_seen"] == 0
    with pytest.raises(ValueError):
        decompose([("I", "A", 0, 1, 0)])


def test_transport_bounds_do_not_relabel_clean_attempts():
    from experiments.contrast_fork.sensitivity import repeat, risk_bounds

    data = {
        ("x", "q9", "A", "1"): {"strict": 0, "failed_requests": 0, "interrupted": 0},
        ("x", "q9", "A", "2"): {"strict": 0, "failed_requests": 0, "interrupted": 1},
        ("x", "q9", "F", "1"): {"strict": 1, "failed_requests": 0, "interrupted": 0},
        ("x", "q9", "F", "2"): {"strict": 0, "failed_requests": 1, "interrupted": 0},
    }
    assert risk_bounds(data, "F", "A") == [0, 50, 100]
    assert repeat(data, "A")["affected"] == 1
    assert repeat(data, "F")["first_only"] == 1


def test_fixed_archive_headroom_counts_both_directions():
    from experiments.contrast.availability import build

    result = build()
    for study, (team, owner) in {
        "D": ("open", "single"),
        "F": ("relay", "single"),
        "G": ("relay", "single"),
        "H": ("relay", "single"),
        "I": ("F", "A"),
    }.items():
        z = result["pairs"][study]
        unknown = z.get("unknown", 0)
        left = result[study + "." + team]
        right = result[study + "." + owner]
        assert z["complete"] + unknown == left["n"] == right["n"]
        assert z["complete"] == sum(
            z[k] for k in ("both", "none", "team_only", "owner_only")
        )
        assert z["team_only"] - right["missed"] <= z["beyond_owner"] <= z["team_only"]
        assert z["owner_only"] - left["missed"] <= z["beyond_team"] <= z["owner_only"]
        for totals in (left, right):
            assert totals["strict"] + totals["missed"] == totals["available"]
            assert (
                totals["available"] + totals["none_seen"] + totals["interrupted"]
                == totals["n"]
            )
