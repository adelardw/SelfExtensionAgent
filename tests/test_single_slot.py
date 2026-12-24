"""Training-free scheduler and simulated loopback server. No generated code is run."""

import asyncio
import json

import httpx
import pytest

from experiments.single_slot import local
from experiments.single_slot.controller import SingleSlot
from experiments.single_slot.replay import OUT, ROOT, SUITE, key, read
from experiments.swarm_loops.analyze import audit_cell, summary

LEFT = "def a(x): return x+1\ndef b(x): return 0"
RIGHT = "def a(x): return 0\ndef b(x): return a(x)"
GOOD = "def a(x): return x+1\ndef b(x): return a(x)"


async def verify(label, src):
    return "x + 1" in src and (label == "a" or "return a(x)" in src)


def controller(replies, verifier=verify, **kwargs):
    roles = []
    active = False

    async def propose(req):
        nonlocal active
        assert not active and not req.context
        active = True
        roles.append(req.role)
        await asyncio.sleep(0)
        active = False
        return replies[len(roles) - 1]

    return SingleSlot(("a", "b"), verifier, propose, **kwargs), roles


def test_stops_before_spending_again():
    engine, roles = controller([GOOD])
    assert asyncio.run(engine.run())
    assert roles == ["implement"] and engine.spent == 1
    with pytest.raises(ValueError):
        asyncio.run(engine.run())
    engine, _ = controller([LEFT], calls=1, checks=1)
    assert asyncio.run(engine.run()) is None


def test_recombines_before_request_and_reserves_future_checks():
    engine, roles = controller([LEFT, RIGHT], compose_early=True)
    assert asyncio.run(engine.run())
    assert roles == ["implement", "reason"]
    assert engine.events[-1]["actors"] == {"a": "node-1", "b": "node-2"}
    joint = [e for e in engine.events if e.get("check") == "*"][-1]
    assert joint["ok"] and joint["bindings"] == engine.events[-1]["bindings"]
    engine, roles = controller(
        [LEFT, RIGHT, GOOD], compose_early=True, calls=3, checks=3
    )
    assert asyncio.run(engine.run())
    assert len(roles) == engine.spent == 3 and engine.limit == 3


def test_inconclusive_and_stale_stop_dispatch():
    async def unknown(*args):
        return None

    engine, roles = controller([GOOD], unknown)
    assert asyncio.run(engine.run()) is None and engine.invalid and len(roles) == 1
    valid = True

    async def superseded(*args):
        nonlocal valid
        valid = False
        return True

    engine, roles = controller([GOOD], superseded, current=lambda: valid)
    assert asyncio.run(engine.run()) is None and engine.invalid and len(roles) == 1


@pytest.mark.parametrize("calls,checks", [(0, 3), (3, 2), (5, 6), (True, 1)])
def test_bad_cap(calls, checks):
    with pytest.raises(ValueError):
        controller([], calls=calls, checks=checks)


def test_one_frozen_endpoint_no_network(monkeypatch):
    attempted, outcomes = [], iter([LEFT, GOOD])

    def transport(req):
        assert req.url.host == "127.0.0.1" and req.url.port == 8081
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "test", "meta": {"n_params": 9_000_000_000}}]},
            )
        if req.url.path == "/props":
            return httpx.Response(200, json={})
        assert req.url.path == "/v1/chat/completions"
        payload = json.loads(req.content)
        assert payload["model"] == "test" and not payload.get("tools")
        attempted.append(payload["messages"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"content": next(outcomes)})}}
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            },
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(transport), **kw),
    )
    monkeypatch.setattr(local, "inspect", lambda: {"status": "verified"})

    async def public(task, label, src):
        return await verify(label, src)

    monkeypatch.setattr(local, "check", public)
    task = local.Task(
        "swe", "increment", {"a": "assert a(1)==2", "b": "assert b(1)==2"}
    )
    result = asyncio.run(local.solve(task, model="test", calls=4))
    assert result["public_pass"] and result["usage"]["calls"] == 2
    assert result["roles"] == ["implement", "reason"]
    assert attempted[0][1] == attempted[1][1] and attempted[0][0] != attempted[1][0]
    assert result["budget"]["accounted"] == 160
    assert "return 0" not in str(attempted[1])


def test_audit_recorded_usage_and_joint_evidence():
    from collections import Counter

    from experiments.swarm_loops.analyze import fingerprint
    from experiments.swarm_loops.run import messages
    from src.harness.loops import Request

    original = summary()["rows"]
    observer = read(ROOT / "replay.json")
    stress = read(ROOT / "stress.json")
    proposals = {p.stem: read(p) for p in (ROOT / "calls").glob("*.json")}
    for prefix in ("", "caps-"):
        report = read(OUT / (prefix + "report.json"))
        cells = read(OUT / (prefix + "selections.json"))
        assert len(cells) == len(report["rows"])
        assert {c["case"] + "-" + c["arm"] for c in cells} == set(report["rows"])
        totals = {}
        for cell in cells:
            case, arm = cell["case"], cell["arm"]
            row = report["rows"][case + "-" + arm]
            assert row["selected"] == cell["source"]
            ref = read(ROOT / "selection" / f"{case}-pool.json")
            assert row["same_as_pool"] == (key(ref["source"]) == cell["source"])
            assert cell["used"] == ref["used"][: len(cell["used"])]
            if case == "cache" and row["strict"]:
                assert stress[row["selected"]] is False
            if cell["source"]:
                oracle = read(ROOT / "census" / (case + ".json"))["grades"]
                assert oracle[cell["source"]][1] == row["strict"]
            asks = [e for e in cell["events"] if e["kind"] == "ask"]
            for name, event in zip(cell["used"], asks, strict=True):
                req = Request(
                    event["role"], tuple(event["targets"]), "root", "", event["actor"]
                )
                assert (
                    fingerprint(messages(SUITE[case], req)) == proposals[name]["prompt"]
                )
            stats = audit_cell(cell, bool(row["strict"]), proposals)
            assert all(row[k] == v for k, v in stats.items())
            totals.setdefault(arm, Counter()).update(stats)
            if arm == "serial":
                pruned = observer[case + "-pool"]["pruned"]
                assert row["selected"] == pruned["selected"]
                assert row["checks"] == pruned["checks"]
                assert (
                    row["same_as_pool"]
                    and row["strict"] == original[case + "-pool"]["strict"]
                )
        for arm, counts in totals.items():
            for metric, value in counts.items():
                assert value == pytest.approx(report["totals"]["all"][arm][metric])
