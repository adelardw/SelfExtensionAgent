"""Audit identities and scoring without connecting to any provider."""

from collections import Counter

import pytest

from experiments.crosscheck import audit, recovery, retry, run

read = audit.read


def test_pilot_records_include_every_arm_and_replacement():
    pairs = audit.audit()
    scores = read(run.ROOT / "scores.json")
    before = read(run.ROOT / "replay.json")
    assert len(scores["rows"]) == 2 * len(run.CASES) * len(run.MODELS)
    assert len(pairs) == before["totals"]["evaluated"] == len(before["rows"])
    assert before["script"] == audit.core.fingerprint(
        (run.ROOT / "audit.py").read_text()
    )
    for (p, row, trial), replay in zip(pairs, before["rows"], strict=True):
        assert (row["case"], row["model"]) == (replay["case"], replay["model"])
        assert read(p)["hash"] == replay["original"]
        assert replay["after"] == row["artifact"]
        assert replay["delivered"]
        assert replay["changed"] == (
            run.crosscheck.fingerprint(trial["answer"]) != replay["original"]
        )
    assert sum(r["public"] for r in scores["rows"]) == len(list(retry.blocks()))


@pytest.mark.parametrize(
    "reason",
    [
        "unequal caps",
        "trial hash",
        "incomplete matrix",
        "paired scores",
        "original hash",
    ],
)
def test_audit_fails_closed(monkeypatch, reason):
    def altered(path):
        data = read(path)
        if path.name == "manifest.json" and reason == "unequal caps":
            data["config"][run.MODELS[0]]["recursive"]["max_cost_usd"] *= 1.5
        elif path.name == "scores.json" and reason == "incomplete matrix":
            data["rows"].pop()
        elif path.parent.name == "runs" and reason == "trial hash":
            data["answer"] += " "
        elif path.name == "scores.json" and reason == "paired scores":
            data["totals"]["recursive"]["ok"] += 1
        elif path.parent.name == "incumbents" and reason == "original hash":
            data["source"] += " "
        return data

    monkeypatch.setattr(audit, "read", altered)
    with pytest.raises(ValueError, match=reason):
        audit.audit()


def test_no_hidden_admission(monkeypatch):
    def public_only(path):
        assert path.parent.name == "runs"
        record = read(path)
        return {k: record[k] for k in ("case", "usage", "arm", "public", "answer")}

    expected = list(retry.blocks())
    monkeypatch.setattr(retry, "read", public_only)
    assert expected == list(retry.blocks())


@pytest.mark.parametrize("folder", [retry.ROOT, recovery.ROOT])
def test_same_starting_files_and_no_silent_rewrites(folder):
    spec = read(folder / "manifest.json")
    data = read(folder / "scores.json")
    first = read(retry.ROOT / "manifest.json")
    assert spec["settings"] == first["settings"]
    assert spec["blocks"] == first["blocks"]
    from unittest.mock import patch

    from experiments.adaptive_verification.archive import before

    inventory = before(audit.core.source_hashes())
    with patch.object(audit.core, "source_hashes", return_value=inventory):
        assert first["sources"] == recovery.previous()
    assert first["sources"] == audit.core.fingerprint(inventory)
    inventory["src/harness/crosscheck.py"] = retry.digest(
        (run.ROOT / "original/recovery.snapshot").read_text()
    )
    assert read(recovery.ROOT / "manifest.json")["sources"] == audit.core.fingerprint(
        inventory
    )
    assert spec["scripts"] == {
        key: retry.digest((run.ROOT / key).read_text()) for key in spec["scripts"]
    }
    expected = list(retry.blocks())
    assert spec["blocks"] == [[n, m, a, retry.digest(d)] for n, m, a, d in expected]
    rows = data["rows"]
    for row, (name, model, origin, draft) in zip(rows, expected, strict=True):
        assert [row["case"], row["model"], row["origin"], row["source"]] == [
            name,
            model,
            origin,
            retry.digest(draft),
        ]
        path = folder / origin / f"{name}-{run.MODELS.index(model)}-recursive.json"
        trial = read(path)
        assert row["hash"] == audit.core.fingerprint(trial)
        assert row["final"] == retry.digest(trial["answer"])
        assert row["changed"] == (row["source"] != row["final"])
        events = trial["events"]
        first_preview = next(e for e in events if e["kind"] == "preview")
        assert (
            first_preview["actor"] == "main"
            and first_preview["digest"] == row["source"]
        )
        choice = next(e for e in events if e["kind"] == "selection")
        assert choice["selected"] == row["final"]
        replacement = next(
            (e for e in events if e["kind"] == "crosscheck-replace"), None
        )
        if replacement:
            assert (
                replacement["method"],
                replacement["source"],
                replacement["replacement"],
            ) == (row["method"], row["source"], row["final"])
        assert row["faithful"] == bool(
            first_preview["ok"] and (not row["changed"] or replacement)
        )
        if row["changed"] and not replacement:
            # A failed first preview may trigger ordinary repair before crosscheck.
            # Such runs must count as failures in the fixed-input comparison.
            assert not first_preview["ok"] and not row["ok"] and not row["faithful"]
            assert any(
                e["kind"] == "preview" and e["digest"] == row["final"] and e["ok"]
                for e in events[
                    : next(
                        i
                        for i, e in enumerate(events)
                        if e["kind"] == "crosscheck-plan"
                    )
                ]
            )
        else:
            assert row["changed"] == bool(row["method"])
        assert "main" not in trial["actors"]
        kinds = Counter(e["kind"] for e in trial["events"])
        assert kinds["crosscheck-recover"] <= 1 and kinds["crosscheck-replace"] <= 1
        assert row["ok"] == bool(
            row["faithful"]
            and row["within"]
            and row["after"]
            and trial["public"]
            and trial["status"] == "done"
        )
    totals = data["totals"]
    for key in ("before", "ok", "changed", "within", "faithful", "calls", "tokens"):
        assert totals[key] == sum(row[key] for row in rows)
    assert totals["wins"] - totals["losses"] == totals["ok"] - totals["before"]
    assert totals["compared"] == sum(row["differences"] is not None for row in rows)
    assert totals["conflicts"] == sum(bool(row["differences"]) for row in rows)
    assert len(rows) == totals["count"]
