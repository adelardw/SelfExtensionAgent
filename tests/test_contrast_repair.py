"""Assignment-level checks for the three failure interventions. No API calls."""

import asyncio
from types import SimpleNamespace

import pytest

from experiments.contrast_admission import report as f
from experiments.contrast_admission import run
from experiments.contrast_capacity import report as capacity
from experiments.contrast_followup import report as followup
from experiments.contrast_peer import report as e
from experiments.contrast_peer.policy import messages
from experiments.contrast_repair import report as d
from src.harness.action_policy import Room
from src.harness.peer_sequence import sequential
from src.harness.recovery_cost import Quote


@pytest.mark.parametrize("arm", ["masked", "deferred", "relay"])
@pytest.mark.parametrize("available,worth", [(1, 0.8), (2, -0.1), (2, 0.8)])
def test_admission_never_bypasses_budget_or_negative_price(arm, available, worth):
    state = {"arm": arm, "quotes": [], "events": {}}
    token = run.CONTEXT.set(state)

    def select():
        return run.choose(
            lambda *a, **kw: None,
            Room(3000, available, 50),
            0.005,
            {"repair": 1, "pair": worth},
            {"repair": Quote(500, 1, 7, 0.0002), "pair": Quote(1000, 2, 14, 0.0004)},
            stage="wave",
        )

    try:
        use_pair = available == 2 and worth > 0 and arm != "masked"
        assert select() == ("pair" if use_pair else "repair")
        assert select() == "repair"
        assert f.decisions(state, arm)["override"] == int(use_pair)
    finally:
        run.CONTEXT.reset(token)


def test_cancellation_requires_a_shareable_first_success():
    sent = []
    events = []
    result = SimpleNamespace(actor="a", passed=True)

    async def job(j):
        sent.append(j)
        return result

    outcome = asyncio.run(
        sequential(
            SimpleNamespace(shareable=lambda a: a == "a"),
            SimpleNamespace(
                current=lambda: True, record=lambda v, **kw: events.append(v)
            ),
            [1, 2],
            job,
        )
    )
    assert sent == [1] and outcome == [result, None] and events == ["peer-saved"]


def test_task_signs_and_cell_gains_are_distinct():
    cases = [("X", "first", 1), ("X", "first", 1), ("Y", "second", -1)]
    s = f.paired(cases)
    assert (s["task_wins"], s["task_losses"], s["p"]) == (1, 1, 1)
    assert s["ci"] == [33.333333, 33.333333] and s["diff"] == 33.333333
    assert e.holm({"x": 0.01, "z": 0.011, "y": 1.0}) == {"x": 0.03, "z": 0.03, "y": 1.0}


def test_only_retain_gets_source():
    v = {"fn": "f", "prompt": "Return x."}
    a, b = "f(3)==3", "f(7)==7"
    src = "UNIQUE_SENTINEL"
    requests = {arm: str(messages(v, src, (a, b), arm)) for arm in e.ARMS}
    assert [arm for arm, s in requests.items() if src in s] == ["retain"]
    assert requests["static"].replace(a, b) == requests["routed"]
    assert all(t not in requests["fresh"] for t in (a, b))


def test_lineage_requires_an_earlier_donor_and_accepted_revision():
    packets = [
        {"actor": "a", "edges": []},
        {"actor": "b", "edges": [("peer_evidence", "a", "sig")]},
    ]
    row = {
        "packets": packets,
        "probes": [{"kind": "preview", "actor": "b", "digest": "id"}],
        "final": "id",
    }
    grade = {
        "status": ["checked", "checked"],
        "public": [True],
        "passed": 1,
        "total": 1,
    }
    out = f.lineage(row, {"id": grade}, 1)
    assert out["delivered_preview"] == 1
    assert not f.lineage(row, {"id": dict(grade, passed=0)}, 0)["preview_strict"]
    assert not f.lineage(dict(row, final="other"), {"id": grade}, 1)[
        "delivered_preview"
    ]
    with pytest.raises(ValueError, match="donor"):
        f.lineage(dict(row, packets=packets[::-1]), {"id": grade}, 1)


@pytest.mark.parametrize("study", [d, e, f, followup, capacity])
def test_reports_equal_archived_analyses(study):
    assert study.report() == d.read(study.HERE / "report.json")


def test_independent_scan_of_selected_revisions():
    """Compare the archived estimates with a separate count starting from the final file."""
    for study in (d, f, followup, capacity):
        plan = d.read(study.HERE / "plan.json")
        grades = d.read(study.HERE / "grades.json")
        totals = d.read(study.HERE / "report.json")["summary"]["all"]
        counts = dict.fromkeys({arm for _, _, arm in plan["jobs"]}, 0)
        files = list((study.HERE / "runs").glob("*.json"))
        assert len(files) == len(plan["jobs"])
        for path in files:
            r = d.read(path)
            task, m, a = r["job"]
            cfg = plan["config"][m][a]
            if not (r["public"] and r["status"] == "done" and r["final"]):
                continue
            if (
                r["seconds"] > cfg["max_wall_seconds"]
                or r["usage"]["cost"] > cfg["max_cost_usd"]
                or r["usage"]["tokens"] > cfg["max_total_tokens"]
                or len(r["actors"]) > 6
                or r["usage"]["calls"] > 6
                or r["peak"] > 1
            ):
                continue
            g = grades[task][r["final"]]
            if g["status"] != ["checked", "checked"] or not all(g["public"]):
                continue
            counts[a] += int(
                all(g["held"]) if study is d else g["passed"] == g["total"]
            )
        assert counts == {a: v["strict"] for a, v in totals.items()}


def test_archived_rejections_remain_out_of_sample():
    first = set(d.read(d.HERE / "public.json"))
    second = set(d.read(e.HERE / "public.json"))
    assert first.isdisjoint(second)
    f_states = {(k, m) for k, m, _ in d.read(f.HERE / "plan.json")["jobs"]}
    e_open = {
        (gate["task"], gate["model"])
        for p in (e.HERE / "blocks").glob("*.gate")
        if (gate := d.read(p))["requests"]
    }
    assert f_states == e_open
    assert (
        len(
            {
                d.read(study.HERE / "plan.json")["runtime"]
                for study in (d, e, f, followup, capacity)
            }
        )
        == 1
    )


def test_capacity_trial_has_same_problems_and_aggregate_budget():
    original = d.read(followup.HERE / "plan.json")
    widened = d.read(capacity.HERE / "plan.json")
    assert original["data"] == widened["data"]
    assert sorted(original["jobs"]) == sorted(widened["jobs"])
    assert original["cap"] == widened["cap"]
    for m in d.MODELS:
        for a in followup.ARMS:
            before = original["config"][m][a]
            after = widened["config"][m][a]
            assert before["max_output_tokens"] == 1500
            assert after == {**before, "max_output_tokens": 3000}
    p = d.read(capacity.HERE / "report.json")
    q = d.read(followup.HERE / "report.json")
    assert p["sensitivity"]["gap"]["diff"] == pytest.approx(
        p["primary"]["diff"] - q["primary"]["diff"], abs=1.1e-6
    )
    for key, summary in (("G", q), ("H", p)):
        table = p["post_assignment_truncation"][key]
        assert sum(v["n"] for v in table.values()) == summary["primary"]["n"]
        assert sum(v["wins"] for v in table.values()) == summary["primary"]["cell_wins"]
        assert (
            sum(v["losses"] for v in table.values())
            == summary["primary"]["cell_losses"]
        )
