import pytest

from experiments.compact_policy import queue, run


def test_budget_closed_prefix():
    rows = [
        {"cost": 0.0007, "solved": False},
        {"cost": 0.0003, "solved": True},
        {"cost": 0.0001, "solved": True},
        {"cost": 0.0, "solved": True},
    ]
    assert list(queue.prefix(rows, queue.PRIMARY)) == rows[:2]
    assert list(queue.prefix(rows, queue.PRIMARY - 1)) == rows[:1]
    with pytest.raises(ValueError):
        list(queue.prefix([{"cost": -1}], queue.PRIMARY))


def test_two_models_are_one_paired_queue():
    tasks = list(range(32))
    rows = [
        {
            "arm": arm,
            "model": model,
            "case": task,
            "cost": 0.0005 if arm == "base" else 0.00025,
            "block": task // 16,
            "dataset": task % 2,
            "solved": True,
            "cost_estimated": False,
            "failed_requests": 0,
        }
        for task in tasks
        for model in run.MODELS
        for arm in run.ARMS
    ]
    got = queue.throughput(rows[::-1], tasks, queue.PRIMARY)
    assert got["solved"] == {"base": 32, "direct": 64}
    assert got["queue_deltas"] == [4] * 8
    assert got["criterion"] and got["p"] == 2 / 256
    rows[0]["cost_estimated"] = True
    assert not queue.throughput(rows, tasks, queue.PRIMARY)["criterion"]
    with pytest.raises(ValueError):
        queue.throughput(rows[1:], tasks, queue.PRIMARY)
    with pytest.raises(ValueError):
        queue.throughput(rows + [rows[0]], tasks, queue.PRIMARY)


def test_disjoint_tasks_same_caps_and_models():
    prior, current = [run.load(p / "manifest.json") for p in (run.OUTPUT, queue.OUTPUT)]
    assert not set(prior["tasks"]).intersection(current["tasks"])
    assert prior["settings"] == current["settings"]
    for entry in current["settings"]:
        a, b = entry["base"].copy(), entry["direct"].copy()
        assert a.pop("swarm_direct_build") is False
        assert b.pop("swarm_direct_build") is True
        assert a == b
    tasks = list(current["tasks"])
    for i in range(0, len(tasks), 4):
        assert sum(t.startswith("HumanEval_") for t in tasks[i : i + 4]) == 2
    assert len(set(map(tuple, current["jobs"]))) == len(tasks) * 4 == 256


def test_quota_is_debited_before_next_task():
    from experiments.compact_policy.quota import debit

    row = {
        "admitted": ["main", "child"],
        "usage": {"calls": 1},
        "status": "paused",
        "job": [0, "id", 1, "direct"],
    }
    assert debit(2, row) == 0
    with pytest.raises(ValueError):
        debit(1, row)
    skipped = dict(row, admitted=[], usage={"calls": 0}, status="not_started")
    assert debit(0, skipped) == 0
    with pytest.raises(ValueError):
        debit(1, skipped)


def test_quota_has_no_recycled_tasks():
    from experiments.compact_policy import quota

    spec = run.load(quota.OUTPUT / "manifest.json")
    for folder in (run.OUTPUT, queue.OUTPUT):
        prior = run.load(folder / "manifest.json")
        assert prior["settings"] == spec["settings"]
        assert not set(prior["tasks"]) & set(spec["tasks"])
    assert spec["quota"] == quota.QUOTA == 6
    groups = list(quota.groups(spec))
    assert len(groups) == 64
    for i in range(0, len(groups), 4):
        assert len({tuple(j[1] for j in g) for g in groups[i : i + 4]}) == 1
        assert {tuple(j[2:]) for g in groups[i : i + 4] for j in g} == {
            (m, a) for m in range(2) for a in run.ARMS
        }
    assert len({tuple(j) for group in groups for j in group}) == 256
