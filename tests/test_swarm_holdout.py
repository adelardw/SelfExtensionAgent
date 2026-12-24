"""Audit all fixed pilot panels. Saved model answers are inert data."""

import pytest

from experiments.swarm_holdout import report


@pytest.mark.parametrize("name", report.PANELS)
def test_bound_attempts_and_paired_decisions(name):
    result = report.read(report.ROOT / "audit.json")[name or "initial"]
    assert report.panel(name) == result
    for d in result["by_arm"].values():
        assert d["over"] == 0
        assert (
            d.get("worker_replacements", 0)
            <= d["success_with_workers"]
            <= d["delegated"]
        )
        assert d["success"] <= min(d["artifact"], d["public"])


@pytest.mark.parametrize(
    "tamper", ["omit", "duplicate", "usage", "answer", "pooled", "limit"]
)
def test_audit_rejects_an_invalid_block(monkeypatch, tamper):
    read = report.read

    def changed(p):
        r = read(p)
        if p.name == "scores.json":
            if tamper == "omit":
                r["rows"].pop()
            if tamper == "duplicate":
                r["rows"][0] = r["rows"][1]
            if tamper == "pooled":
                r["paired"]["solo"]["wins"] += 1
        if p.name == "manifest.json" and tamper == "limit":
            next(iter(r["config"].values()))["recursive"]["max_cost_usd"] *= 2
        if "actors" in r:
            if tamper == "usage":
                r["usage"]["tokens"] += 1
            if tamper == "answer":
                r["answer"] += " "
        return r

    monkeypatch.setattr(report, "read", changed)
    with pytest.raises(ValueError, match="Inconsistent trial"):
        report.panel("recheck")
