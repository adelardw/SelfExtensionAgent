"""Audit the archived blocks offline. Never serve a saved answer to the agent."""

import json

import pytest

from experiments.field_trial import analysis, report


def test_sign_test_clusters_and_ties():
    assert analysis.sign_test([0, 0, 0]) == 1
    assert analysis.sign_test([1, 0, -1]) == 1
    assert analysis.sign_test([3] * 6) == 0.03125
    assert analysis.sign_test([-1] * 7) == 0.015625


def test_published_blocks_are_complete_and_bound_to_the_raw_records():
    expected = json.loads(
        (report.Path(report.__file__).parent / "results.json").read_bytes()
    )
    for name in report.SERIES:
        data = report.block(name)
        assert data == expected[name or "initial"]
        assert not any(row["over"] for row in data["by_arm"].values())


@pytest.mark.parametrize("kind", ["drop", "duplicate", "change"])
def test_audit_fails_closed(monkeypatch, kind):
    load = report.load

    def corrupt(path):
        result = load(path)
        if path.name == "scores.json":
            if kind == "drop":
                result["rows"].pop()
            if kind == "duplicate":
                result["rows"][-1] = result["rows"][0]
        if kind == "change" and "actors" in result:
            result["answer"] += " "
        return result

    monkeypatch.setattr(report, "load", corrupt)
    with pytest.raises(ValueError, match="inconsistent trial"):
        report.block("screened")
