"""Audit cloud runs and joint quotes without accessing a provider."""

from collections import Counter

import pytest

from experiments.joint_policy import repeat, report
from experiments.joint_policy import run as pilot
from experiments.joint_policy.run import run
from experiments.recovery_cost import run as recovery
from experiments.recovery_cost import transfer


@pytest.mark.parametrize("series", [pilot, repeat])
def test_matched_effect_and_limits(series):
    rows = report.audit(series)
    assert len(rows) == 36 and all(r["within"] for r in rows)
    manifest = run.run.read(series.ROOT / "manifest.json")
    assert len(manifest["jobs"]) == len(rows)
    for pair in manifest["settings"].values():
        before = pair["previous"]
        assert before["max_cost_usd"] == 0.009
        assert before["max_wall_seconds"] == 320
        assert before["max_total_tokens"] == 64000
        assert before["orchestration"]["allocation"]["max_model_calls"] == 12
        assert before["swarm_recovery"] and not before["swarm_joint"]
        assert pair["recursive"] == {**before, "swarm_joint": True}
    for r in rows:
        for e in r["events"]:
            if e["kind"] != "joint-choice":
                continue
            assert r["arm"] == "recursive"
            score = max([0] + [v["score"] for v in e["alternatives"]])
            for option in e["alternatives"]:
                for k, need in option["detection"].items():
                    room = e["slots" if k == "calls" else k]
                    assert room is None or need + option["repair"][k] <= room + 0.001
            if score == 0:
                assert e["selected"] == "retain"
            else:
                assert any(
                    v["method"] == e["selected"] and v["score"] == score
                    for v in e["alternatives"]
                )


def test_separated_tasks():
    goals = {c.goal() for series in (recovery, transfer) for c in series.CASES.values()}
    assert len(pilot.CASES) == 6
    for c in pilot.CASES.values():
        assert c.goal() not in goals and c.independent not in c.goal()
        assert c.public in c.goal()
        compile(c.public + "\n" + c.independent, "tests", "exec")
    first, second = (
        run.run.read(series.ROOT / "manifest.json") for series in (pilot, repeat)
    )
    assert first["sources"] != second["sources"]
    for field in ("settings", "tasks", "jobs", "prompt", "criterion"):
        assert first[field] == second[field]


def test_first_series_and_retrospective():
    data = report.summary()
    assert [data["arms"][arm]["ok"] for arm in run.ARMS[-2:]] == [9, 11]
    assert data["arms"]["recursive"]["unfinished_valid"] == 4
    assert data["joint"]["receipts"] == {"team": 8, "extremes": 6, "retain": 1}
    replay = run.run.read(pilot.ROOT / "replay.json")
    assert replay["sources"] == run.run.read(pilot.ROOT / "manifest.json")["sources"]
    assert replay["script"] == run.core.fingerprint(
        (pilot.ROOT.parent / "first/report.snapshot").read_text()
    )
    assert Counter(
        (r["hidden"], bool(r["before"]), bool(r["after"]), bool(r["unknown"]))
        for r in replay["rows"]
    ) == {
        (False, False, True, False): 6,
        (True, False, False, False): 5,
        (False, False, False, False): 1,
    }


def test_repeat_receipts():
    data = report.summary(repeat)
    assert (data["pairs"]["wins"], data["pairs"]["losses"]) == (5, 2)
    assert not data["pairs"]["passes"]
    assert data["arms"]["previous"]["by_domain"] == [4, 5, 0]
    assert data["arms"]["recursive"]["by_domain"] == [3, 5, 4]
    assert data["arms"]["recursive"]["unfinished_valid"] == 1
    assert data["joint"]["admitted_designer_inputs"] == 14
    assert data["joint"]["evidence"] == {"model": 3, "definition": 6, "unavailable": 6}
