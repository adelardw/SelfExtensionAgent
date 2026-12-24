"""No inference or execution of stored candidates in this audit."""

from hashlib import sha256
from pathlib import Path

import pytest

from experiments.verification import audit, reference

ROOT = audit.ROOT
read = audit.read


def test_frozen_sources_and_design():
    inventory = audit.recorded()
    past = read(ROOT / "offline.json")
    assert past["sources"] == audit.core.fingerprint(inventory)
    assert past["runner"] == audit.core.fingerprint((ROOT / "offline.py").read_text())
    for name, file in (
        ("initial/verification.snapshot", "initial/offline.json"),
        ("pilot/strict.snapshot", "recheck.json"),
    ):
        inventory["src/harness/verification.py"] = sha256(
            (ROOT / name).read_bytes()
        ).hexdigest()
        assert read(ROOT / file)["sources"] == audit.core.fingerprint(inventory)
    assert len(audit.audit()) == 54
    assert read(ROOT / "reference.json")["fixtures"] == audit.core.fingerprint(
        {k: vars(v) for k, v in reference.fixtures().items()}
    )


@pytest.mark.parametrize("tamper", ["budget", "answer", "pairing", "summary"])
def test_resists_changes_to_protocol_or_results(monkeypatch, tamper):
    def altered(path):
        data = read(path)
        if path.name == "manifest.json" and tamper == "budget":
            data["config"][audit.run.MODELS[0]]["recursive"]["max_total_tokens"] += 1
        if path.parent.name == "runs" and tamper == "answer":
            data["answer"] += " "
        if path.name == "scores.json" and tamper == "pairing":
            data["rows"].pop()
        if path.name == "scores.json" and tamper == "summary":
            data["totals"]["recursive"]["ok"] += 1
        return data

    monkeypatch.setattr(audit, "read", altered)
    with pytest.raises(ValueError):
        audit.audit()


def test_every_public_python_answer_was_rechecked():
    expected = {
        r["hash"]: r for r, d in audit.audit() if r["public"] and r["domain"] != "lean"
    }
    assert len(expected) == 20
    for name in ("reference.json", "recheck.json"):
        data = read(ROOT / name)
        assert len(data["rows"]) == len(expected)
        assert {r["hash"] for r in data["rows"]} == expected.keys()
        for row in data["rows"]:
            assert row["artifact"] == expected[row["hash"]]["artifact"]
            if name == "reference.json":
                assert not row["credit"] or row["available"] and row["matched"]
    assert read(ROOT / "reference.json")["runner"] == audit.core.fingerprint(
        Path(reference.__file__).read_text()
    )


def test_complete_archived_cohorts():
    for group, folder in (
        ("primary", audit.run.past.ROOT),
        ("replay", audit.run.past.ROOT / "replay"),
    ):
        accepted = {
            row["hash"] for row in read(folder / "scores.json")["rows"] if row["public"]
        }
        for version in ("offline.json", "initial/offline.json", "current.json"):
            results = read(ROOT / version)[group]
            assert len(accepted) == len(results["rows"])
            assert {r["hash"] for r in results["rows"]} == accepted
            for arm, stats in results["totals"].items():
                subset = [r for r in results["rows"] if r["arm"] == arm]
                assert stats["errors_caught"] == sum(
                    bool(r["failed"]) and not r["artifact"] for r in subset
                )
                assert stats["correct_blocked"] == sum(
                    bool(r["failed"]) and r["artifact"] for r in subset
                )


def test_new_source_and_historical_verdicts():
    original = read(ROOT / "offline.json")
    current = read(ROOT / "current.json")
    assert current["sources"] == read(ROOT / "reference.json")["sources"]
    for cohort in ("primary", "replay"):
        for old, new in zip(
            original[cohort]["rows"], current[cohort]["rows"], strict=True
        ):
            for key in (
                "hash",
                "artifact",
                "passed",
                "failed",
                "inconclusive",
                "eligible_proxy",
            ):
                assert old[key] == new[key]
