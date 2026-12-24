"""Audit matched settings and archived Swarm outcomes without any API requests."""

from collections import Counter

import pytest

from experiments.recovery_cost import controlled, report, transfer
from experiments.recovery_cost import run as fresh
from experiments.recovery_cost.run import run


@pytest.mark.parametrize("study,n", [(fresh, 12), (controlled, 5), (transfer, 9)])
def test_equal_limits_and_separation(study, n):
    with study.study():
        manifest = study.manifest()
        assert len(run.CASES) == n
        assert list(run.jobs()) == manifest["jobs"]
        assert len(set(run.jobs())) == n * 3 * 2
        for arms in manifest["settings"].values():
            before = arms["previous"]
            assert arms["recursive"] == {**before, "swarm_recovery": True}
            assert before["swarm_recovery"] is False
            assert before["max_total_tokens"] == 64000
            assert before["max_wall_seconds"] == 320
            assert before["max_cost_usd"] == 0.009
            assert before["orchestration"]["allocation"]["max_model_calls"] == 12
        for case in run.CASES.values():
            assert case.public in case.goal()
            assert case.independent.strip() and case.independent not in case.goal()
            compile(case.public + "\n" + case.independent, "checks", "exec")


def test_sealed_fresh_pairs_and_all_failures():
    data = report.summary()
    before, after = data["arms"]["previous"], data["arms"]["recursive"]
    assert before["n"] == after["n"] == 36
    assert before["over"] == after["over"] == 0
    assert (before["ok"], after["ok"]) == (22, 21)
    assert (before["rate_limited"], after["rate_limited"]) == (2, 1)
    assert (before["tokens"], after["tokens"]) == (308919, 310235)
    cmp = data["comparison"]
    assert (cmp["wins"], cmp["losses"], cmp["p"], cmp["passes"]) == (4, 5, 1, False)
    diag = data["diagnostics"]
    assert diag["runs_with_choice"] == 21 and diag["switched"] == 11
    assert diag["attempts"]["independent"]["passed"] == 0
    assert diag["sensitivity_without_429_pairs"] == {
        "pairs": 33,
        "previous": 21,
        "recursive": 20,
    }


def test_controlled_writes_are_frozen_and_shared():
    data = report.audit(controlled)
    assert len(data) == 30
    for case in controlled.CASES:
        files = controlled.draft(case)
        assert set(files) == set(controlled.CASES[case].targets)
        assert all(files.values())
        assert Counter(r["arm"] for r in data if r["case"] == case) == {
            "previous": 3,
            "recursive": 3,
        }
    assert all(r["within"] for r in data)
    assert sum(r["ok"] for r in data) == 14
    assert report.diagnostics(data)["calibration"]["components"]["over_calls"] == 3


@pytest.mark.parametrize("study", [fresh, controlled, transfer])
def test_recorded_decisions_respect_quotes_and_zero_option(study):
    for row in report.audit(study):
        for event in row["events"]:
            if event["kind"] != "recovery-choice":
                continue
            selected = event["selected"]
            assert event["scores"][selected] == max(event["scores"].values())
            assert not set(event["scores"]).intersection(event["excluded"])
            if selected != "return":
                assert event["scores"][selected] > 0
                for field, amount in event["costs"][selected].items():
                    assert event[field] is None or amount <= event[field] + 1e-8


def test_transfer_disjoint_and_wave_receipts():
    assert not set(fresh.CASES).intersection(transfer.CASES)
    assert {t.goal() for t in fresh.CASES.values()}.isdisjoint(
        t.goal() for t in transfer.CASES.values()
    )
    rows = report.audit(transfer)
    assert len(rows) == 54
    assert all(r["within"] for r in rows)
    for row in rows:
        if row["arm"] != "recursive":
            continue
        batches = [e for e in row["events"] if e["kind"] == "contract-wave"]
        priced = [
            e
            for e in row["events"]
            if e["kind"] == "recovery-choice"
            and e["stage"] == "component-wave"
            and e["selected"] == "components"
        ]
        assert len(batches) == len(priced)
        for actual, event in zip(batches, priced, strict=True):
            assert len(actual["roles"]) <= event["costs"]["components"]["calls"]


def test_external_regrade_matches_all_transfer_receipts():
    scores = run.run.read(transfer.ROOT / "scores.json")
    replay = run.run.read(transfer.ROOT / "regrade.json")
    assert replay["scores"] == run.core.fingerprint(scores)
    assert replay["n"] == len(scores["rows"]) == 54
    assert replay["differences"] == []
    data = report.summary(transfer)
    assert [data["arms"][arm]["ok"] for arm in ("previous", "recursive")] == [12, 13]
    assert data["comparison"]["passes"] is False
    diag = data["diagnostics"]
    assert diag["runs_with_choice"] == 10 and diag["switched"] == 6
    assert (
        diag["calibration"]["components"]["quoted_calls"]
        == diag["attempts"]["components"]["calls"]
        == 6
    )
    assert diag["tokens_by_domain"]["project"] == [145342, 89397]
