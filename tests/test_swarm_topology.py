"""Integration with the real scheduler and its persisted ownership tree."""

import asyncio
import json
from itertools import product

import pytest
from test_potential_workers import owner, schedule
from test_retained_workers import finish
from test_workflows import FINISH, Script, tool

from src.coding.minds import MindScheduler
from src.coding.topology import depths, plan, reparent
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_two_individually_legal_moves_can_form_a_cycle():
    p = {"main": "", "a": "main", "b": "main"}
    assert plan(p, {"a": "b"}, 3)["a"] == 2
    assert plan(p, {"b": "a"}, 3)["b"] == 2
    with pytest.raises(ValueError, match="cycle"):
        plan(p, {"b": "a", "a": "b"}, 3)


def test_depth_certificate_exhaustive():
    ids = ("main", "a", "b", "c", "d")
    ok = 0
    for owners in product(ids, repeat=4):
        p = dict(zip(ids, ("", *owners), strict=True))
        expected = {}
        for node in ids:
            v = node
            for i in range(len(ids)):
                if v == "main":
                    expected[node] = i
                    break
                v = p[v]
        if len(expected) < len(ids):
            with pytest.raises(ValueError):
                depths(p, 4)
        else:
            assert depths(p, 4) == expected
            ok += 1
    assert ok == 125


async def team(tmp_path, **conf):
    (tmp_path / "doc.txt").write_text("ships at noon")
    script = Script(
        *[
            step
            for i in range(4)
            for step in (
                tool("read", path="doc.txt"),
                dict(FINISH, summary=f"shipment {i}"),
            )
        ]
    )
    o = owner(tmp_path, script, swarm_topology=True, **conf)
    jobs = []
    for task, parent in (
        ("schedule", "main"),
        ("calendar", "main"),
        ("shipment", "mind-1"),
    ):
        jobs.append(
            await finish(
                o,
                task,
                parent=parent,
                tools=["read", "share", "context", "resume_agent"],
            )
        )
    return o, *jobs


def operation(o, child, target):
    return {
        "action": "reparent",
        "id": child.id,
        "root": target.id,
        "version": o.scheduler.topology_version,
    }


def test_move_subtree_reopen_and_restore(tmp_path):
    async def run():
        o, a, b, leaf = await team(tmp_path)
        q = operation(o, a, b)
        assert (
            q["version"]
            == json.loads(
                (await o.ws.execute("context", {"action": "swarm"}))["output"]
            )["version"]
        )
        result = await o.ws.execute("context", q)
        assert result["ok"], result
        assert (a.depth, leaf.depth, a.parent) == (2, 3, b.id)
        assert b.id in o.control.ancestors(leaf.id)
        assert a.memory.inherited["parent"] == b.id and not leaf.memory.reads
        assert not (
            await o.ws.execute(
                "resume_agent", {"id": a.id, "instructions": "Look again"}
            )
        )["ok"]
        assert o.subtask_ledger(b.id)["items"][0]["followup"]
        saved = MindScheduler(
            o.control, o.supervisor, dict(o.config, resume=True), o.ws
        )
        assert saved.nodes[a.id].parent == b.id
        assert saved.nodes[leaf.id].depth == 3
        assert saved.topology_version == q["version"] + 1
        with pytest.raises(ValueError, match="Stale"):
            reparent(o, o.scheduler.nodes["main"], q)
        split = operation(o, a, o.scheduler.nodes["main"])
        assert (await o.ws.execute("context", split))["ok"]
        assert leaf.depth == 2 and b.id not in o.control.ancestors(leaf.id)
        assert o.scheduler.created == 3
        result = await o.ws.execute(
            "resume_agent", {"id": a.id, "instructions": "What day?"}
        )
        assert result["ok"], result
        await o.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "reason",
    [
        "cycle",
        "budget",
        "stale",
        "active",
        "hidden",
        "steered",
        "cancelled",
        "permission",
        "pending",
        "archived",
        "disabled",
        "foreign",
        "no-report",
        "unsupported",
        "damaged",
        "pause",
        "selection",
        "missing",
        "private",
    ],
)
def test_failed_moves_are_atomic(tmp_path, reason):
    o, a, b, leaf = asyncio.run(team(tmp_path))
    root = o.scheduler.nodes["main"]
    args = operation(o, a, b)
    if reason == "cycle":
        args["root"] = leaf.id
    if reason == "budget":
        o.scheduler.config["max_depth"] = 2
    if reason == "stale":
        (tmp_path / "doc.txt").write_text("changed")
    if reason == "active":
        leaf.status = "running"
    if reason == "hidden":
        leaf.context = "isolated"
    if reason == "steered":
        o.control.history.append({"target": b.id, "text": "new goal"})
    if reason == "cancelled":
        o.control.cancelled_agents.add(b.id)
    if reason == "permission":
        b.ceiling -= {"read"}
    if reason == "pending":
        o.control.post("different task")
    if reason == "archived":
        leaf.archive = "digest"
    if reason == "disabled":
        o.config["swarm_topology"] = False
    if reason == "foreign":
        root = b
    if reason == "no-report":
        a.memory.summary = "private"
    if reason == "unsupported":
        a.advisory = True
    if reason == "damaged":
        a.memory.evidence.append("999")
    if reason == "pause":
        o.control.pause = True
    if reason == "selection":
        leaf.selecting = True
    if reason == "missing":
        args["root"] = "unknown"
    if reason == "private":
        b.context = "isolated"
    checkpoint = o.ws.directory / "minds.json"
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError):
        reparent(o, root, args)
    assert (
        a.parent == "main"
        and leaf.depth == 2
        and b.id not in o.control.ancestors(leaf.id)
    )
    assert before == checkpoint.read_bytes()
    asyncio.run(o.close())


def test_rollback_on_write_error(tmp_path, monkeypatch):
    o, a, b, leaf = asyncio.run(team(tmp_path))
    args = operation(o, a, b)

    def fail():
        raise OSError("no space")

    monkeypatch.setattr(o.scheduler, "persist", fail)
    old = a.memory
    with pytest.raises(OSError):
        reparent(o, o.scheduler.nodes["main"], args)
    assert a.parent == "main" and leaf.depth == 2 and a.memory is old
    assert b.id not in o.control.ancestors(leaf.id)
    assert o.scheduler.topology_version == args["version"]
    asyncio.run(o.close())


def test_cross_group_request_does_not_subscribe(tmp_path):
    o, a, b, leaf = asyncio.run(team(tmp_path))
    args = {"action": "bridge", "query": "shipment", "root": leaf.id}

    def read():
        return asyncio.run(o.workspace(b).execute("context", args))

    assert json.loads(read()["output"])["report"]["author"] == leaf.id
    assert b.following == [] and leaf.parent == a.id
    (tmp_path / "doc.txt").write_text("changed")
    assert json.loads(read()["output"])["report"] is None
    a.context = "isolated"
    assert not read()["ok"]
    asyncio.run(o.close())


@pytest.mark.parametrize(
    "reply,worker",
    [("strong", "second"), ("abstain", "first"), ("outage", "first"), ("steer", None)],
)
def test_rank_only_if_current(tmp_path, reply, worker):
    o = owner(tmp_path, Script(FINISH), swarm_selector="jev")

    async def request(state, questions):
        assert set(state) == {"goal", "options"}
        assert "hidden observation" not in str(state)
        if reply == "outage":
            raise ValueError("unavailable")
        if reply == "steer":
            o.control.post("another task", interrupt=False)
        p = 0.51 if reply == "abstain" else 0.85
        return {
            "inspect": {
                "choice": "option_1",
                "probabilities": {"local": 0.01, "option_0": 0.99 - p, "option_1": p},
            }
        }

    o.selector.request = request
    o.scheduler.nodes["main"].memory.observations.append("hidden observation")
    result = asyncio.run(o.dispatch(schedule("select", "first", "second")))
    if worker:
        assert o.scheduler.nodes[result[0]["id"]].task == worker
    else:
        assert o.scheduler.created == 0
        assert len(o.scheduler.nodes["main"].potential) == 2
    asyncio.run(o.close())


@pytest.mark.parametrize(
    "flags", [{"same_model": True}, {"backend": "llama_cpp"}, {"backend": "ollama"}]
)
def test_local_constraint(tmp_path, flags):
    with pytest.raises(ValueError):
        owner(tmp_path, swarm_selector="liquid", **flags)


def test_new_parent_can_request_a_followup(tmp_path):
    async def run():
        o, a, b, leaf = await team(tmp_path)
        assert (await o.ws.execute("context", operation(o, a, b)))["ok"]
        generation = a.generation
        result = await o.workspace(b).execute(
            "resume_agent", {"id": a.id, "instructions": "Check delivery time again"}
        )
        assert result["ok"], result
        assert a.parent == b.id and a.generation > generation
        assert leaf.parent == a.id and o.scheduler.created == 3
        await o.close()

    asyncio.run(run())


def test_native_topology_is_explicit():
    from src.coding.native_tools import parameters

    for enabled in (False, True):
        properties = parameters("context", topology=enabled)["properties"]
        allowed = properties["action"]["enum"]
        assert ("version" in properties) == enabled
        assert ("bridge" in allowed) == enabled
        assert ("reparent" in allowed) == enabled
