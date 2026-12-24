"""Offline-only checks for the matched studies. Never download or run model code."""

import json
from pathlib import Path

import pytest

from experiments.external_plus.cases import CACHE, SOURCES
from src.harness.recovery import fingerprint

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "external_plus"


def read(path):
    return json.loads(path.read_text())


def test_complete_archive_without_dataset():
    report = read(ROOT / "report.json")
    total = 0
    check = read(ROOT / "recheck.json")
    assert fingerprint(check) == report["recheck"]["fingerprint"]
    for folder in ROOT.glob("*/manifest.json"):
        summary = report[folder.parent.name]
        assert fingerprint(read(folder)) == summary["manifest_fingerprint"]
        scores = read(folder.parent / "scores.json")
        assert fingerprint(scores) == summary["scores_fingerprint"]
        rows = scores["rows"]
        assert len({(r["model"], r["case"], r["arm"]) for r in rows}) == len(rows)
        assert len(rows) == sum(a["n"] for a in summary["arms"].values())
        if folder.parent.name in check["results"]:
            for row, mark in zip(
                rows, check["results"][folder.parent.name], strict=True
            ):
                assert row["hash"] == mark["hash"]
                assert mark["matches"] == (row["hidden"] == mark["hidden"])
        total += len(rows)
    assert total == report["accounting"]["n"] == 282


@pytest.fixture(scope="module")
def studies():
    if not all((CACHE / f"{name}.jsonl.gz").exists() for name in SOURCES):
        pytest.skip("Offline cache not prepared")
    from experiments.external_plus import report

    return report


def test_rebuild_report(studies):
    assert studies.report() == read(ROOT / "report.json")


def test_fixed_drafts(studies):
    for r in studies.audit(studies.formats):
        base = studies.formats.draft(r["case"], r["model"])
        assert "main" not in r["actors"]
        if not any(e["kind"] == "refute-select" for e in r["events"]):
            assert r["answer"] == base["answer"]


def test_balanced_settings(studies):
    r = studies
    for series, a, b, key in (
        (r.pilot, "no_verify", "recursive", "swarm_verification"),
        (r.confirm, "previous", "compact", "swarm_compact"),
        (r.confirm, "compact", "recursive", "swarm_refute"),
        (r.formats, "json", "recursive", "swarm_literal_examples"),
        (r.releases, "no_recovery", "recursive", "swarm_recovery"),
        (r.paging, "first_page", "recursive", "repair_paging"),
        (r.body, "span", "recursive", "repair_body"),
        (r.scope, "span", "recursive", "repair_body"),
    ):
        for m in r.MODELS:
            first, second = series.settings(a, m), series.settings(b, m)
            assert first.pop(key) is False
            assert second.pop(key) is True
            assert first == second
            for arm in series.ARMS:
                cfg = series.settings(arm, m)
                assert cfg["model"] == m
                assert (
                    cfg["max_total_tokens"],
                    cfg["max_cost_usd"],
                    cfg["max_wall_seconds"],
                    cfg["orchestration"]["allocation"]["max_model_calls"],
                ) == (64000, 0.009, 320, 12)


def test_function_scope_preserves_file(studies, tmp_path, monkeypatch):
    s = studies.scope
    monkeypatch.setattr(s.sources, "tree", lambda repo: tmp_path)
    fn = 'def f(n):\n    """Fixed."""\n    # fixed note\n    x = n  # inside\n    return x+1\n\ndef g():\n    pass\n'
    (tmp_path / "f.py").write_text(fn)
    c = s.FunctionFault(
        "repo",
        "swe",
        "f.py",
        "public",
        "    x = n  # inside\n",
        "\ndef g",
        (("x+1", "x-1"),),
        "test",
    )
    left, orig, broken, right = c.parts()
    assert left + orig + right == fn
    assert left + broken + right == fn.replace("x+1", "x-1")
    assert s.repair.piece(c, fn.replace("  # inside", ""))
    assert not s.repair.piece(c, fn.replace("def g", "def z"))
    assert not s.repair.piece(c, fn.replace("f(n)", "f(y)"))
