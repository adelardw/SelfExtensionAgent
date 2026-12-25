"""One-slot optional assignments, checkpoint safety and separate memory lifetimes."""

import asyncio
import json

import pytest
from test_parallel_minds import setup
from test_project_tools import SPEC
from test_workflows import FINISH, PLAN, Script, fork, tool

from src.coding.budget import TokenBudget
from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Turn
from src.coding.native_tools import compile_tools
from src.coding.orchestration import scoped_schema
from src.coding.potential import LIMIT
from src.coding.project_tools import ProjectTools
from src.coding.worker_archive import location
from src.coding.workflows import automatic_swarm
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def owner(root, model=None, **config):
    o = setup(
        root,
        model,
        potential_workers=True,
        root_delegation_min_observations=0,
        delegation_min_observations=0,
        worker_source_bytes=0,
        **config,
    )
    o.control.execution = "auto"
    o.scheduler.nodes["main"].task = "Review parser errors"
    return o


def schedule(op, *tasks):
    return Turn.model_validate(
        dict(fork(*[("inspect", task) for task in tasks]), schedule=op)
    )


def test_real_turns_and_native_transport(tmp_path):
    cfg = automatic_swarm({"orchestration": {"enabled": True}})
    assert cfg["orchestration"]["potential_workers"]
    cfg["orchestration"]["potential_workers"] = False
    assert not automatic_swarm(cfg)["orchestration"]["potential_workers"]
    schema = scoped_schema(Turn, {"read"}, potential=True)
    spec = next(
        d["function"]
        for d in compile_tools(schema)
        if d["function"]["name"] == "delegate"
    )
    assert "select" in spec["parameters"]["properties"]["schedule"]["enum"]
    with pytest.raises(ValueError):
        scoped_schema(Turn, {"read"}).model_validate(schedule("select").model_dump())
    script = Script(
        PLAN,
        tool("tree"),
        schedule("queue", "Review access logs", "Inspect parser errors").model_dump(),
        schedule("select").model_dump(),
        FINISH,
        FINISH,
    )
    result = asyncio.run(
        CodingHarness(
            tmp_path,
            model=script,
            config={
                "orchestration": {
                    "enabled": True,
                    "max_nodes": 4,
                    "potential_workers": True,
                    "local_slots": 1,
                }
            },
        ).run("Review parser errors")
    )
    assert not script.steps and result["status"] == "done", result["summary"]
    assert script.packets[3]["subtasks"]["optional"]["count"] == 2
    assert script.packets[4]["task"] == "Inspect parser errors"
    assert script.packets[5]["subtasks"]["optional"]["count"] == 1
    assert len(result["agents"]) == 1


@pytest.mark.asyncio
async def test_thousand_alternatives_and_checkpoint(tmp_path):
    script = Script(FINISH)
    o = owner(tmp_path, script, max_nodes=2)
    for i in range(0, LIMIT, 50):
        await o.dispatch(
            schedule("queue", *[f"Question {j}" for j in range(i, i + 50)])
        )
    assert o.scheduler.created == 0 and not script.packets and not o.readviews
    assert len(o.subtask_ledger()["optional"]["top"]) == 3
    with pytest.raises(ValueError, match="limit"):
        await o.dispatch(schedule("queue", "one more"))
    assert not o.scheduler.nodes["main"].needs_followup
    await o.close()
    o = owner(tmp_path, script, max_nodes=2, resume=True)
    node = o.scheduler.nodes["main"]
    assert len(node.potential) == 1000
    node.memory.observations.append({"error": "Question 812"})
    result = await o.dispatch(schedule("select"))
    assert result[0]["status"] == "done" and script.packets[0]["task"] == "Question 812"
    assert o.scheduler.remaining == 0 and len(node.potential) == 999
    assert "Question 40" not in json.dumps(script.packets[0])
    await o.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "plan",
        "paused",
        "cancelled",
        "stale",
        "new_goal",
        "steer",
        "budget",
        "depth",
        "reserve",
        "dollars",
        "calls",
        "advisory",
    ],
)
async def test_no_inference_on_veto(tmp_path, reason):
    script = Script()
    o = owner(tmp_path, script)
    node = o.scheduler.nodes["main"]
    await o.dispatch(schedule("queue", "Read metadata"))
    if reason == "plan":
        o.control.execution = "plan"
    if reason == "paused":
        o.control.pause = True
    if reason == "cancelled":
        o.control.cancelled_agents.add("main")
    if reason == "stale":
        o.ws.revision += 1
    if reason == "new_goal":
        node.task = "Different request"
    if reason == "steer":
        o.control.post("Inspect documentation instead")
        o.control.drain()
    if reason == "budget":
        o.harness.token_budget = TokenBudget(1000)
    if reason == "depth":
        o.config["max_depth"] = 0
    if reason == "reserve":
        b = o.harness.token_budget = TokenBudget(3000)
        b.token_floor = 1800
    if reason == "dollars":
        b = o.harness.token_budget = TokenBudget(3000)
        b.usd_limit = b.usd = 0.01
    if reason == "calls":
        b = o.harness.token_budget = TokenBudget(3000)
        b.protect(script, calls=1, main=1, tokens=0, usd=0)
    if reason == "advisory":
        node.advisory = True
    if reason in {
        "budget",
        "reserve",
        "stale",
        "new_goal",
        "steer",
        "dollars",
        "calls",
    }:
        assert (await o.dispatch(schedule("select")))[0]["status"] == "unstarted"
    else:
        with pytest.raises(ValueError):
            await o.dispatch(schedule("select"))
    assert len(node.potential) == 1 and not script.packets and not o.scheduler.created
    await o.close()


@pytest.mark.asyncio
async def test_queue_is_private_atomic_and_optional(tmp_path):
    o = owner(tmp_path, Script(FINISH))
    node = o.scheduler.nodes["main"]
    lead = o.scheduler.create(
        "main", Branch(mode="review", task="Review issues", tools=[])
    )
    await o.dispatch(schedule("queue", "Search logs", "Search   logs"), parent=lead.id)
    assert not node.potential and len(lead.potential) == 1
    assert "Search logs" not in json.dumps(o.subtask_ledger())
    bad = schedule("select", "Other", "Write change")
    bad.branches[-1].mode = "implement"
    with pytest.raises(ValueError):
        await o.dispatch(bad, parent=lead.id)
    with pytest.raises(ValueError):
        await o.dispatch(schedule("queue", node.task), parent=lead.id)
    assert len(lead.potential) == 1
    await o.dispatch(schedule("select"), parent=lead.id)
    assert not lead.potential and o.scheduler.nodes["mind-2"].parent == lead.id
    await o.dispatch(schedule("queue", "Another uncertainty"))
    await o.dispatch(schedule("clear"))
    assert not node.potential
    await o.close()


@pytest.mark.asyncio
async def test_corrupt_checkpoint_does_not_authorize_write(tmp_path):
    o = owner(tmp_path)
    await o.dispatch(schedule("queue", "Inspect issue"))
    checkpoint = o.ws.directory / "minds.json"
    await o.close()
    data = json.loads(checkpoint.read_text())
    next(iter(data[0]["runtime"]["potential"].values()))["mode"] = "implement"
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        owner(tmp_path, resume=True)


@pytest.mark.asyncio
async def test_serial_selection_cannot_double_start(tmp_path):
    event = asyncio.Event()

    class Wait:
        async def __call__(self, messages, schema, effort):
            event.set()
            await asyncio.Event().wait()

    o = owner(tmp_path, Wait())
    job = asyncio.create_task(o.dispatch(schedule("select", "A", "B")))
    await asyncio.wait_for(event.wait(), 2)
    with pytest.raises(ValueError):
        await o.dispatch(schedule("select"))
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert o.scheduler.created == 1
    assert len(o.scheduler.nodes["main"].potential) == 1
    assert o.scheduler.nodes["mind-1"].status == "interrupted"
    await o.close()


@pytest.mark.parametrize(
    "mode", ["focused", "keep", "forget", "tamper", "stale", "release"]
)
@pytest.mark.asyncio
async def test_archived_window_lifecycle(tmp_path, mode):
    for name in ("alpha", "beta"):
        (tmp_path / f"{name}.txt").write_text(f"payload-{name}")
    m = Script(
        tool("read", path="alpha.txt"), tool("read", path="beta.txt"), FINISH, FINISH
    )
    o = owner(tmp_path, m)
    await o.dispatch(schedule("select", "Review both sources"))
    n = o.scheduler.nodes["mind-1"]
    assert n.memory.reads and n.status == "done"
    assert (await o.ws.execute("context", {"action": "archive", "id": n.id}))["ok"]
    p = location(o, n)
    assert p.exists() and not n.memory.reads
    assert o.subtask_ledger()["items"][0]["archived"]
    await o.close()
    o = owner(tmp_path, m, resume=True)
    n = o.scheduler.nodes["mind-1"]
    assert n.archive and not n.memory.reads
    if mode == "tamper":
        p.write_text("{}")
    if mode == "stale":
        (tmp_path / "alpha.txt").write_text("different")
    if mode in {"forget", "release"}:
        assert (await o.ws.execute("context", {"action": mode, "id": n.id}))["ok"]
        assert not p.exists()
    result = await o.ws.execute(
        "resume_agent",
        {
            "id": n.id,
            "instructions": "Look again at alpha.txt",
            "memory": "focused" if mode == "focused" else "keep",
        },
    )
    if mode in {"release", "stale", "tamper"}:
        assert not result["ok"] and len(m.packets) == 3
    else:
        assert result["ok"] and not p.exists()
        reads = m.packets[-1]["working_memory"]["inspected_content"]
        assert set(reads) == (
            {"alpha.txt", "beta.txt"}
            if mode == "keep"
            else {"alpha.txt"}
            if mode == "focused"
            else set()
        )
    await o.close()


@pytest.mark.asyncio
async def test_tool_in_testing_is_not_reusable_or_removable(tmp_path, monkeypatch):
    o = owner(tmp_path)
    helper = o.ws.project_tools = ProjectTools(tmp_path, "session")
    started = asyncio.Event()

    async def hold(code, inputs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("src.coding.project_tools._run", hold)
    task = asyncio.create_task(o.ws.execute("make_tool", SPEC))
    await asyncio.wait_for(started.wait(), 2)
    assert not helper.catalog() and helper.testing == {"twice"}
    assert not (await o.ws.execute("context", {"action": "drop_tool", "id": "twice"}))[
        "ok"
    ]
    assert not (await o.ws.execute("make_tool", SPEC))["ok"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not helper.testing and not helper.items
    await o.close()


@pytest.mark.asyncio
async def test_localize_without_generating_a_thousand_tasks(tmp_path):
    (tmp_path / "a.py").write_text(
        "def parser_errors(): pass\nraise Exception('never execute')"
    )
    (tmp_path / "b.py").write_text("def review(): pass")
    (tmp_path / "hidden.env").write_text("parser_errors")
    m = Script(tool("read", path="a.py"), FINISH)
    o = owner(tmp_path, m)
    turn = Turn(
        action="delegate",
        role="inspect",
        task="Where are parser errors?",
        schedule="locate",
    )
    assert (await o.dispatch(turn))[0]["status"] == "done"
    assert o.scheduler.created == 1 and not o.scheduler.nodes["main"].potential
    assert "a.py" in m.packets[0]["task"] and "never execute" not in json.dumps(
        m.packets[0]
    )
    assert (await o.dispatch(turn))[0]["status"] == "unstarted"
    lead = o.scheduler.create(
        "main", Branch(mode="inspect", task="Explore", tools=["read"])
    )
    with pytest.raises(ValueError):
        await o.dispatch(turn, parent=lead.id)
    assert len(m.packets) == 2
    await o.close()


@pytest.mark.asyncio
async def test_queue_does_not_spend_last_delegation(tmp_path):
    m = Script(
        PLAN,
        tool("tree"),
        schedule("queue", "Review metadata").model_dump(),
        schedule("select").model_dump(),
        FINISH,
        FINISH,
    )
    config = {
        "max_delegates": 1,
        "orchestration": {"enabled": True, "max_nodes": 2, "potential_workers": True},
    }
    result = await CodingHarness(tmp_path, model=m, config=config).run(
        "Review the data"
    )
    assert result["status"] == "done" and result["delegates"] == 1 and not m.steps


@pytest.mark.asyncio
async def test_stale_archive_remains_discardable_under_exhausted_budget(tmp_path):
    (tmp_path / "source.txt").write_text("alpha")
    o = owner(tmp_path, Script(tool("read", path="source.txt"), FINISH))
    await o.dispatch(schedule("select", "Read source.txt"))
    node = o.scheduler.nodes["mind-1"]
    assert (await o.ws.execute("context", {"action": "archive", "id": node.id}))["ok"]
    (tmp_path / "source.txt").write_text("changed")
    o.ws.revision += 1
    b = o.harness.token_budget = TokenBudget(1)
    b.spent = 1
    assert (await o.ws.execute("context", {"action": "forget", "id": node.id}))["ok"]
    assert not node.archive
    await o.close()


@pytest.mark.asyncio
async def test_user_change_before_tool_approval(tmp_path, monkeypatch):
    o = owner(tmp_path)
    helper = o.ws.project_tools = ProjectTools(tmp_path, "session")

    async def confirm(_):
        assert helper.proposed == {"twice"} and not helper.testing and not helper.items
        o.control.pause = True
        return True

    monkeypatch.setattr(hitl, "full_auto", lambda: False)
    monkeypatch.setattr(hitl, "confirm", confirm)
    result = await o.ws.execute("make_tool", SPEC)
    assert (
        not result["ok"]
        and not helper.items
        and not helper.proposed
        and not helper.testing
    )
    await o.close()
