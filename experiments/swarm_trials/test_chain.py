"""Verify the stored protocol and receipts without executing model code."""

import json
from pathlib import Path

import pytest

from experiments.swarm_trials.chain import ARMS, HIDDEN, PUBLIC, TASKS, digest


def read(path):
    return json.loads(path.read_text())


TRIALS = ("graph_chain", "graph_review", "graph_contract")


@pytest.mark.parametrize("trial", TRIALS)
def test_accounting_and_graph_transfer(trial):
    folder = Path(__file__).parent / trial
    manifest = read(folder / "manifest.json")
    assert manifest["script"] == digest(
        Path(__file__).with_name("chain.py").read_bytes()
    )
    summary = read(folder / "results.json")
    assert set(summary) == set(ARMS)
    stress = read(folder / "stress.json")
    assert stress["oracle"] == digest(
        Path(__file__).with_name("chain_stress.py").read_bytes()
    )
    count = stress["trials_per_input_kind"]
    common = None
    for arm in ARMS:
        settings = manifest["settings"][arm]
        assert settings["model"] == "qwen/qwen3.5-9b"
        assert settings["source_prefetch_bytes"] == 0
        limits = (
            settings["max_cost_usd"],
            settings["max_total_tokens"],
            settings["max_wall_seconds"],
            settings["orchestration"]["allocation"]["max_model_calls"],
        )
        assert limits == (common or limits)
        common = limits
        for check in stress["arms"][arm]:
            assert set(check) == {"iterator_errors", "list_errors"}
            assert all(0 <= num <= count for num in check.values())
        earlier = set()
        steps = summary[arm]["passed"]
        assert 1 <= len(steps) <= len(TASKS)
        assert summary[arm]["complete"] == (len(steps) == len(TASKS) and all(steps))
        for i, passed in enumerate(steps):
            row = read(folder / f"{arm}-{i}.json")
            assert row["hash"] == digest(row["source"].encode())
            assert row["usage"]["model"] == settings["model"]
            assert 0 <= row["usage"]["cost"] <= limits[0]
            assert 0 <= row["usage"]["tokens"] <= limits[1]
            assert 0 <= row["usage"]["calls"] <= limits[3]
            if passed or i < len(steps) - 1:
                assert row["status"] == "done" and row["public"]
            if arm != "adaptive":
                assert row["delivered"] == row["graph"] == []
                continue
            if earlier:
                assert any(
                    r["agent"] == "main" and set(r["ids"]) == earlier
                    for r in row["delivered"]
                )
            assert all(set(r["ids"]) <= earlier for r in row["delivered"])
            if row["public"]:
                graph = row["graph"]
                assert [n["files"] for n in graph] == [
                    [p.target] for p in TASKS[: i + 1]
                ]
                assert graph[-1]["needs"] == ([graph[i - 1]["id"]] if i else [])
                earlier.add(graph[-1]["id"])
        if len(steps) < len(TASKS):
            assert not (folder / f"{arm}-{len(steps)}.json").exists()
            assert not row["public"] or row["status"] != "done"


def test_same_protocol_before_and_after():
    root = Path(__file__).parent
    manifests = [read(root / name / "manifest.json") for name in TRIALS]
    assert len({m.pop("harness") for m in manifests}) == len(manifests)
    assert all(m == manifests[0] for m in manifests)
    assert manifests[0]["cap"] == 0.081
    for public, hidden, p in zip(PUBLIC, HIDDEN, TASKS, strict=True):
        assert hidden.strip() not in public + p.goal
        compile(public + "\n" + hidden, p.reference, "exec")


def test_archive_is_separate_and_rechecked():
    root = Path(__file__).parent
    data = read(root / "recomposed.json")
    assert data["script"] == digest((root / "recompose.py").read_bytes())
    for arm, result in data["arms"].items():
        assert result["complete"] == (
            len(result["passed"]) == len(TASKS) and all(result["passed"])
        )
        for index, name in enumerate(result["sources"]):
            assert name in {f"{run}/{arm}-{index}.json" for run in TRIALS}
            artifact = read(root / name)
            assert artifact["public"] and artifact["status"] == "done"
        if result["sources"]:
            assert result["checks"][-len(TASKS) :] == [
                {"stage": None, "level": i, "ok": True} for i in range(len(TASKS))
            ]
        else:
            assert not all(result["candidates"])
