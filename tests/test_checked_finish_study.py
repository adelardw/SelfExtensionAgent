"""Reconcile trial and diagnostic files without running generated code."""

import hashlib
import json
from pathlib import Path

import pytest

from experiments.external_plus.cases import CACHE, SOURCES

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "checked_finish"


def read(name):
    return json.loads((ROOT / name).read_text())


def test_same_replay_input_and_scoped_finish():
    rows = read("replay.json")
    assert len(rows) == 10
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert not a["enabled"] and b["enabled"]
        assert a["invalid_final"] == b["invalid_final"]
        assert a["stem"] == b["stem"]
        proposal = read("../repair_ledger/trial/" + a["stem"] + ".json")["answer"]
        assert (
            a["input"]
            == b["input"]
            == a["output"]
            == hashlib.sha256(proposal.encode()).hexdigest()
        )
        assert a["public"] and b["public"] and b["full"]
        if b["widened"]:
            assert (
                not a["full"]
                and a["failed_sizes"] == [65536, 131072]
                and b["failed_sizes"] == []
            )
            assert b["input"] != b["output"] and not b["recovered"]
            assert (b["status"] == "paused") == b["invalid_final"]
        else:
            assert a["full"] and a["output"] == b["output"]
            assert a["status"] == "paused" and b["status"] == "done"
            assert b["recovered"] and b["calls"] < a["calls"]


def test_comparison_and_independent_controls():
    plan = read("trial/manifest.json")
    for config in plan["config"].values():
        old, new = config["previous"].copy(), config["recursive"].copy()
        for flag in ("swarm_checked_finish", "swarm_range_guard"):
            assert old.pop(flag) is False and new.pop(flag) is True
        assert old == new
        for key in (
            "max_total_tokens",
            "max_cost_usd",
            "max_wall_seconds",
            "max_output_tokens",
        ):
            assert new[key] == config["solo"][key]
        assert (
            new["orchestration"]["allocation"]["max_model_calls"]
            == config["solo"]["orchestration"]["allocation"]["max_model_calls"]
        )
    results = read("trial/scores.json")["rows"]
    assert (
        len(results) == len({(r["case"], r["arm"], r["model"]) for r in results}) == 12
    )
    probes = read("probes.json")
    for key, n in (
        ("agreement", sum(v * v for v in (1, 2, 5, 15, 52))),
        ("closure", 3 * sum(2 ** (k * k) for k in range(1, 4))),
    ):
        assert len(probes[key]) == 8
        assert all(r["n"] == n for r in probes[key].values())
        assert probes[key]["original"]["errors"] == 0 < probes[key]["broken"]["errors"]


def test_audit_and_no_attribution():
    if not all((CACHE / f"{name}.jsonl.gz").exists() for name in SOURCES):
        pytest.skip("Offline cache not prepared")
    from experiments.checked_finish.report import report

    summary = report()
    assert summary == read("report.json")
    arm = summary["arms"]["recursive"]
    assert arm["finish_events"] == arm["widen_events"] == 0
