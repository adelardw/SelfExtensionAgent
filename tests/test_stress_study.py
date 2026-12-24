from unittest.mock import patch

import pytest

from experiments.collective_runtime import fresh_tasks
from experiments.collective_runtime import run as old
from experiments.collective_runtime.audit import (
    collapse_version,
    numeric_version,
    stable_version,
    stress_version,
)
from experiments.stress_policy import run as current
from experiments.stress_policy.audit import paired
from src.harness.stress import plan


def test_registered_protocol():
    with (
        current.study(),
        patch.object(
            old.core,
            "source_hashes",
            return_value=stress_version(old.core.source_hashes()),
        ),
    ):
        data = current.manifest()
        assert old.core.fingerprint(data) == old.core.fingerprint(
            old.read(current.ROOT / "manifest.json")
        )
        assert len(set(data["jobs"])) == len(data["jobs"]) == 144
    assert not set(current.CASES) & (set(old.CASES) | set(fresh_tasks.CASES))
    assert {
        k: sum(c.domain == k for c in current.CASES.values())
        for k in ("swe", "ml", "lean")
    } == {"swe": 4, "ml": 4, "lean": 4}
    assert sum(plan(c.goal()) is not None for c in current.CASES.values()) == 6
    for model in old.MODELS:
        config = data["settings"][model]
        assert config["previous"] == old.settings("recursive", model)
        assert config["recursive"] == {**config["previous"], "swarm_stress": True}
        for key in (
            "model",
            "max_cost_usd",
            "max_total_tokens",
            "max_wall_seconds",
            "max_output_tokens",
            "max_turns",
            "temperature",
        ):
            assert len({c[key] for c in config.values()}) == 1
        assert {
            c["orchestration"]["allocation"]["max_model_calls"] for c in config.values()
        } == {12}
        assert all(
            not c["allow_web"] and not c["learn"] and c["swarm_memory"] == "session"
            for c in config.values()
        )


def test_replay_covers_every_public_python_answer_once():
    result = old.read(current.BASE / "replay.json")
    assert result["source"] == old.core.fingerprint(
        stress_version(old.core.source_hashes())
    )
    eligible = {
        r["hash"]: r["grade"]
        for folder in ("fresh", "runs")
        for r in old.read(old.BASE / folder / "scores.json")["rows"]
        if r["domain"] != "lean" and r["public"]
    }
    assert len(result["rows"]) == len(eligible)
    assert {r["hash"]: r["grade"] for r in result["rows"]} == eligible
    for grade, prefix in ((True, "correct"), (False, "incorrect")):
        for alarm, suffix in ((True, "flagged"), (False, "clear")):
            assert (
                sum(
                    r["grade"] == grade
                    and bool(r["signals"]) == alarm
                    and r["signals"] is not None
                    for r in result["rows"]
                )
                == result["report"]["all"][prefix + "_" + suffix]
            )


def test_no_lean_leak_to_secondary_metrics():
    rows = [
        {
            "case": name,
            "model": m,
            "arm": a,
            "ok": a == "recursive" and c.domain == "lean",
        }
        for name, c in current.CASES.items()
        for m in old.MODELS
        for a in old.ARMS
    ]
    assert paired(rows, "previous") == {"wins": 12, "neither": 24}
    assert paired(rows, "previous", True) == {"neither": 24}


def test_cloud_archive():
    from experiments.stress_policy import audit

    main = audit.check()["totals"]
    hold = audit.holdout_check()
    for totals, size, scores in ((main, 36, [6, 10, 15, 19]), (hold, 18, [4, 4, 9, 6])):
        assert [totals[a]["ok"] for a in old.ARMS] == scores
        assert all(totals[a]["within"] == size for a in old.ARMS)


def test_transfer_archive_and_outages():

    from experiments.cross_model.data import FILES, ROOT

    if not all((ROOT / "inputs" / FILES[k][0]).exists() for k in ("mbpp", "human")):
        pytest.skip("Optional pinned benchmark inputs missing")
    from experiments.stress_policy.diagnostics import report

    result = report()
    totals = result["panels"]["transfer"]["by_arm"]
    assert [totals[a]["ok"] for a in old.ARMS] == [29, 30, 32, 32]
    assert all(totals[a]["within"] == 36 for a in old.ARMS)
    assert result["aggregate_usage"]["within"] == 396
    assert (
        sum(
            sum(row["429"] for row in result["panels"][k]["by_arm"].values())
            for k in ("runs", "transfer", "holdout")
        )
        == 15
    )
    assert result["panels"]["holdout"]["matched_cells"] == 13


@pytest.mark.parametrize("latest", [False, True])
def test_replacement_review_includes_all_numeric_public_passes(latest):
    from experiments.stress_policy import holdout, numeric
    from src.harness.crosscheck import fingerprint

    expected = {}
    for panel in [numeric] if latest else [current, holdout]:
        for row in old.read(panel.ROOT / "scores.json")["rows"]:
            spec = plan(panel.CASES[row["case"]].goal())
            if not row["public"] or not spec or not spec.arrays:
                continue
            raw = old.read(
                panel.ROOT
                / f"{row['case']}-{old.MODELS.index(row['model'])}-{row['arm']}.json"
            )
            replaced = any(
                e["kind"] == "crosscheck-replace"
                and e["replacement"] == fingerprint(raw["answer"])
                for e in raw["events"]
            )
            expected[row["hash"]] = (row["grade"], replaced)
    for prefix, version in (
        ("review", numeric_version(old.core.source_hashes())),
        ("collapse", collapse_version(old.core.source_hashes())),
        ("stable", stable_version(old.core.source_hashes())),
    ):
        suffix = "-numeric.json" if latest else ".json"
        data = old.read(current.BASE / (prefix + suffix))
        assert data["source"] == old.core.fingerprint(version)
        verify_rows(expected, data)


def verify_rows(expected, data):
    rows = data["rows"]
    assert len(rows) == len(expected)
    assert {r["hash"]: (r["grade"], r["replaced"]) for r in rows} == expected
    for label, field, flag in (
        ("pass", "grade", True),
        ("fail", "grade", False),
        ("replacements", "replaced", True),
    ):
        group = [r for r in rows if r[field] is flag]
        assert (
            len(group)
            == data["report"][label if field == "replaced" else label + "_total"]
        )
        assert (
            sum(bool(r["signals"]) for r in group) == data["report"][label + "_flagged"]
        )


def test_latest_protocol_retains_original_arm_settings():
    from experiments.stress_policy import numeric

    manifest = old.read(numeric.ROOT / "manifest.json")
    assert manifest["sources"] == old.core.fingerprint(
        numeric_version(old.core.source_hashes())
    )
    assert manifest["settings"] == old.read(current.ROOT / "manifest.json")["settings"]
    assert len(manifest["jobs"]) == 36
    with (
        numeric.study(),
        patch.object(
            old.core,
            "source_hashes",
            return_value=numeric_version(old.core.source_hashes()),
        ),
    ):
        assert old.core.fingerprint(manifest) == old.core.fingerprint(
            numeric.manifest()
        )
    assert not set(current.CASES) & set(numeric.CASES)
