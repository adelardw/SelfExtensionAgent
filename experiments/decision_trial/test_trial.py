"""Offline checks on the frozen receipts, no provider, toolchain or API key needed."""

import json
from copy import deepcopy
from itertools import product

import pytest

from experiments.decision_trial import ml_runtime, report, run, score
from experiments.decision_trial.lean_panel import proposals
from experiments.decision_trial.run import HERE, F


def read(name):
    return json.loads((HERE / name).read_text())


def test_complete_envelope():
    pilot = read("manifest.json")
    assert len(pilot["order"]) == 24
    assert {tuple(j) for j in pilot["order"]} == set(
        product(run.CASES, range(2), run.ARMS)
    )
    for m in range(2):
        for config in [pilot["config"][m], read(f"forks/plan-{m}.json")["arms"]]:
            a, b = deepcopy(config["single"]), deepcopy(config["swarm"])
            assert a["orchestration"].pop("max_nodes") == 1
            assert b["orchestration"].pop("max_nodes") == 7
            assert a == b
            assert a["orchestration"]["cloud_slots"] == 1
            assert a["orchestration"]["same_model"]
            assert a["provider_only"] == [run.MODELS[m][1]]
    assert read("ml/plan.json")["packages"]["scikit-learn"] == "1.6.1"


def raw():
    return [read("runs/" + run.name_for(*job).name) for job in run.jobs()]


def test_frozen_trajectory_receipts():
    original = raw()
    assert read("score.json")["input"] == F(original)
    initial = {r["case"]: r["initial"] for r in original}
    repeats = [report.load_job(ml_runtime.ROOT, j, initial) for j in ml_runtime.ORDER]
    for partial in [repeats[:-1], repeats + repeats[:1]]:
        with pytest.raises(ValueError):
            report.replace_ml(original, partial)
    corrected = report.replace_ml(original, repeats)
    saved = read("report.json")
    checks = read("score.json")["checks"] | saved["with_sklearn"]
    assert report.summarize(corrected, checks) == saved["corrected"]
    for row in corrected:
        assert row["initial"] == initial[row["case"]]
        assert row["peak"] <= 1 and len(row["packets"]) <= 9
        if row["arm"] == "single":
            assert not row["agents"]
            assert not any(p["actor"] != "main" for p in row["packets"])
        assert all(F(source) == key for key, source in row["candidates"].items())


def test_only_completed_verified_work_counts():
    saved = read("score.json")
    base = next(
        r
        for r in raw()
        if r["public"] and r["model_index"] == 1 and r["case"] == "outage"
    )
    assert score.measure(base, saved["checks"])["accepted"]
    for change in (
        {"status": "paused"},
        {"public": False},
        {"seconds": 151},
        {"peak": 2},
        {"usage": {**base["usage"], "calls": 10}},
        {"usage": {**base["usage"], "cost": 0.01}},
        {"budget": {**base["budget"], "reserved": 1}},
    ):
        result = score.measure({**base, **change}, saved["checks"])
        assert result["valid_final"] and result["incomplete"] and not result["accepted"]
    bad = deepcopy(saved["checks"])
    bad["outage"][base["final"]]["ok"] = False
    assert score.measure(base, bad)["false_public"]
    assert not score.measure(base, bad)["accepted"]


def test_fork_pairs():
    rows = []
    for m in (0, 1):
        plan = read(f"forks/plan-{m}.json")
        for c, key, initial in plan["seeds"]:
            states = [read(f"forks/{c}-{m}-{a}.state.json") for a in run.ARMS]
            assert states[0] == states[1]
            assert states[0]["draft"] == key
            assert states[0]["budget"]["remaining"] == 48000
            assert states[0]["budget"]["call_limit"] == 6
            assert read(f"runs/{c}-{m}-single.json")["initial"] == initial
        for c, idx, arm in plan["jobs"]:
            row = read(f"forks/{c}-{idx}-{arm}.json")
            assert len(row["packets"]) <= 6
            p = next(p for p in row["previews"] if p["actor"] == "main")
            assert p["ok"] is False and p["after_request"] == 0
            assert p["candidate"] == read(f"forks/{c}-{idx}-{arm}.state.json")["draft"]
            rows.append(row)
    result = read("report.json")
    assert report.summarize(rows, result["repair_checks"], True) == result["repair"]


def test_policies_receive_only_typed_variables_in_goal():
    opts = proposals(
        "", "theorem demo {a b : Array Nat} (o : Option Nat) : a = b := by\n"
    )
    assert opts["current"][0] == opts["structural"][0]
    assert len(opts["structural"]) == len(opts["current"]) == 3
    assert opts["structural"][1] == "  cases a <;> cases b <;> simp\n"
    assert not any("cases o" in b for b in opts["structural"])


def test_disjoint_compiler_panels():
    first = read("lean-plan.json")["items"]
    more = read("lean-holdout-plan.json")["items"]
    assert set(first).isdisjoint(key for key, _, _ in more)
    assert len(first) == 36 and len(more) == 23
    assert set(read("namespaces/names.json")) == set(
        report.proof_counts(HERE / "lean-results.json")["excluded"]
    )
    for folder in ("", "namespaces/", "holdout/"):
        for r in read(folder + "lean-results.json"):
            if not r["original"] or r["masked"]:
                continue
            for key in ("current", "structural"):
                assert 1 <= len(r[key]) <= 3
                assert not any(p for _, p in r[key][:-1])
            assert r["current"][0] == r["structural"][0]


def test_probe_ids():
    from experiments.decision_trial.witness import EXTRA, project

    plan = read("witness/plan.json")
    assert plan["properties"] == EXTRA
    for c in EXTRA:
        assert project(c).hidden == ""
        assert project(c).public.startswith(run.CASES[c].public)
    for i, arm in plan["jobs"]:
        test = plan["tests"][i]
        assert not test["ok"] and test["model"] == 0
        assert [i, run.ARMS[1 - run.ARMS.index(arm)]] in plan["jobs"]


def test_saved_comparisons_and_costs():
    from experiments.decision_trial.audit import audit

    summary = audit()
    assert summary == read("summary.json")
    assert summary["runs"] == 60
    assert summary["requests"] >= summary["usage"]["calls"]
    for name, pairs in (("corrected", 12), ("repair", 6), ("witness", 5)):
        totals = summary["comparisons"][name]
        assert totals["pairs"]["n"] == pairs
        for arm in run.ARMS:
            assert totals[arm]["n"] == pairs
            assert totals[arm]["accepted"] <= totals[arm]["any_valid"]
    assert sum(p["n"] for p in summary["compiler"]) == 59


def test_repair_reselected_no_obsolete_ml_seed():
    plan = read("ml-forks/plan.json")
    selected = []
    for c, m, a in ml_runtime.ORDER:
        if a != "single":
            continue
        row = read(f"ml/{c}-{m}-{a}.json")
        p = next((x for x in row["previews"] if x["actor"] == "main"), None)
        if p and p["ok"] is False:
            selected.append([c, m, p["candidate"], row["initial"]])
    assert selected == plan["seeds"]
    for c, m, key, _ in selected:
        left, right = [read(f"ml-forks/{c}-{m}-{a}.state.json") for a in run.ARMS]
        assert left == right and left["draft"] == key
    for r in read("ml-forks/score.json")["rows"]:
        if r["domain"] == "ml":
            assert (r["case"], r["model"]) in {
                (c, run.MODELS[m][0]) for c, m, _, _ in selected
            }


def test_counterexample_interventions_are_separate():
    plan = read("witness/plan.json")
    result = read("witness/score.json")
    assert len(result["rows"]) == len(plan["jobs"])
    assert len(result["probe_vs_hidden"]) == len(plan["tests"])
    for i, test in enumerate(plan["tests"]):
        if test["model"] or test["ok"]:
            continue
        c = test["case"]
        states = [read(f"witness/{i}/{c}-0-{a}.state.json") for a in run.ARMS]
        assert states[0] == states[1]
        assert states[0]["draft"] == test["key"]
        for a in run.ARMS:
            row = read(f"witness/{i}/{c}-0-{a}.json")
            assert len(row["packets"]) <= 6
            assert not result["checks"][c][test["key"]]["ok"]
