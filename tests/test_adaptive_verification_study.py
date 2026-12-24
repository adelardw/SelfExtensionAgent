"""Recompute the acceptance counts from identities and immutable local records only."""

from unittest.mock import patch

from experiments.adaptive_verification import (
    archive_field,
    field,
    final,
    focus,
    report,
    run,
)

core = run.core


def test_archived_and_final_sources_are_reproducible():
    active = core.source_hashes()
    saved = archive_field.before(active)
    with patch.object(core, "source_hashes", return_value=saved):
        assert core.fingerprint(field.manifest()) == core.fingerprint(
            run.read(field.ROOT / "manifest.json")
        )
        items = list(run.retry.blocks())
        assert focus.protocol(items) == run.read(focus.ROOT / "manifest.json")
        with patch.object(core, "source_hashes", return_value=focus.inventory()):
            assert run.protocol(items) == run.read(run.ROOT / "manifest.json")
    from experiments.methods.archive import before

    with patch.object(core, "source_hashes", return_value=before(active)):
        assert core.fingerprint(final.manifest()) == core.fingerprint(
            run.read(final.ROOT / "manifest.json")
        )
    assert active == core.source_hashes()


def test_comparison_requires_executable_evidence():
    for path, full, wrong, flagged, ok in [
        (run.BASE, 21, 4, 3, 27),
        (run.ROOT, 18, 5, 2, 26),
        (focus.ROOT, 32, 9, 6, 27),
    ]:
        row = report.replay(path)
        assert row["count"] == row["within"] == 43 and row["before"] == 26
        assert (
            row["compared"],
            row["compared_wrong"],
            row["flagged_wrong"],
            row["ok"],
        ) == (full, wrong, flagged, ok)


def test_paired_field_experiment():
    summaries = []
    for path in (field.ROOT, final.ROOT):
        summary = report.results(path)
        summaries.append(summary)
        scores = run.read(path / "scores.json")
        assert len(scores["rows"]) == 54
        for arm, totals in scores["totals"].items():
            assert all(summary["by_arm"][arm][k] == v for k, v in totals.items())
        for test in summary["vs"].values():
            assert test["wins"] + test["ties"] + test["losses"] == 18
            assert len(test["task_delta"]) == 6
            assert not test["met"]
    for arm in ("solo", "flat"):
        assert summaries[0]["by_arm"][arm] == summaries[1]["by_arm"][arm]


def test_no_hidden_oracle_in_verifier_packet():
    from src.harness.crosscheck import specification

    for case in run.retry.run.CASES.values():
        spec = specification(case.goal())
        assert case.specification in spec and case.reference not in spec
        assert case.target not in spec and "No input mutation." in spec
        assert case.hidden not in spec and "public.py" not in spec


def test_summary_and_attribution_are_reproducible():
    summary = run.read(run.ROOT / "summary.json")
    assert summary["replays"] == [
        report.replay(folder) for folder in (run.BASE, run.ROOT, focus.ROOT)
    ]
    for name, folder in (("field", field.ROOT), ("final", final.ROOT)):
        assert summary[name] == report.results(folder)
    for i in range(len(field.MODELS)):
        outcome = run.read(final.ROOT / f"append-{i}-recursive.json")
        assert set(outcome["actors"]) == {"main"}
        assert any(
            e.get("actor") == "local-tactic" and e.get("ok") for e in outcome["events"]
        )
        assert outcome["answer"].strip() == "grind"
    assert summary["final"]["vs"]["flat"]["task_delta"] == {
        key: 3 if key == "append" else 0 for key in field.CASES
    }
