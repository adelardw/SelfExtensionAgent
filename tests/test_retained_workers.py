"""One real scheduler, scripted model outputs, no provider or network."""

import asyncio
import json

import pytest
from test_parallel_minds import setup
from test_workflows import FINISH, PLAN, Script, fork, tool

from src.coding.budget import TokenBudget
from src.coding.decision import Branch
from src.coding.harness import CodingHarness
from src.coding.retained import MAX_FOLLOWUPS
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


async def finish(
    owner, text="Report on ranges", *, parent="main", context="auto", tools=None
):
    jobs = [Branch(mode="inspect", task=text, tools=tools or ["read"], context=context)]
    (first,) = await owner.scheduler.group(parent, jobs, owner.run_mind)
    assert first["status"] == "done", first
    return owner.scheduler.nodes[first["id"]]


def test_followup_when_no_new_nodes_allowed(tmp_path):
    (tmp_path / "api.txt").write_text("exclusive end")
    model = Script(
        PLAN,
        tool("tree"),
        fork(("inspect", "Read api.txt")),
        tool("read", path="api.txt"),
        dict(FINISH, summary="Exclusive end"),
        tool("resume_agent", id="mind-1", instructions="How many items in [2,5)?"),
        dict(FINISH, summary="Three"),
        FINISH,
    )
    harness = CodingHarness(
        tmp_path,
        model=model,
        config={
            "orchestration": {
                "enabled": True,
                "local_slots": 1,
                "max_nodes": 2,
                "worker_source_bytes": 0,
            }
        },
    )
    result = asyncio.run(harness.run("Review range semantics"))
    assert result["status"] == "done" and not model.steps
    assert len(result["agents"]) == 1
    assert model.packets[5]["subtasks"]["items"][0]["followup"]
    follow = model.packets[6]
    assert follow["task"] == "How many items in [2,5)?"
    assert (
        follow["working_memory"]["handoff"]["previous_report_unverified"]
        == "Exclusive end"
    )
    assert "exclusive end" in follow["working_memory"]["inspected_content"]["api.txt"]
    assert follow["working_memory"]["plan"] == []
    assert model.packets[-1]["subtasks"]["items"][0]["summary"] == "Three"


@pytest.mark.parametrize(
    "reason",
    [
        "expired",
        "altered",
        "isolated",
        "stale",
        "same",
        "paused",
        "override",
        "profile",
        "cancelled",
        "steered",
        "stopped",
        "unfunded",
        "empty",
        "invalid_memory",
        "independent",
        "reserve",
        "revision",
        "bad_origin",
    ],
)
def test_no_extra_inference_after_veto(tmp_path, reason):
    async def scenario():
        (tmp_path / "api.txt").write_text("exclusive")
        model = Script(tool("read", path="api.txt"), FINISH)
        o = setup(tmp_path, model, worker_source_bytes=0)
        o.control.execution = "auto"
        node = await finish(o, context="isolated" if reason == "isolated" else "auto")
        args = {"id": node.id, "instructions": "Explain a boundary"}
        if reason == "expired":
            o.control.deadline_at = 1
        elif reason == "altered":
            (o.ws.directory / f"{node.memory.evidence[0]}.json").write_text("{}")
        elif reason == "stale":
            (tmp_path / "api.txt").write_text("inclusive")
        elif reason == "same":
            args["instructions"] = " Report   on ranges "
        elif reason == "paused":
            o.control.pause = True
        elif reason == "override":
            o.scheduler.switch(node.id, "reason")
        elif reason == "profile":
            args["profile"] = "implement"
        elif reason == "cancelled":
            o.control.cancelled_agents.add(node.id)
        elif reason == "steered":
            o.control.post("change of goal")
            o.control.drain()
        elif reason == "stopped":
            o.control.execution = "plan"
        elif reason == "unfunded":
            budget = o.harness.token_budget = TokenBudget(1000)
            budget.protect(model, calls=1, main=1, tokens=0, usd=0)
        elif reason == "independent":
            args["instructions"] = "Review this independently"
        elif reason == "reserve":
            budget = o.harness.token_budget = TokenBudget(1000)
            budget.protect(model, calls=4, main=1, tokens=700, usd=0)
            budget.spent = 300
        elif reason == "invalid_memory":
            args["memory"] = "all"
        elif reason == "revision":
            o.ws.revision += 1
        elif reason == "bad_origin":
            node.retained["evidence_refs"]["origin"] = "other"
        elif reason == "empty":
            args["instructions"] = ""
        result = await o.ws.execute("resume_agent", args)
        assert not result["ok"] and node.status == "done" and not node.questions
        assert len(model.packets) == 2
        await o.close()

    asyncio.run(scenario())


def test_checkpoint_and_bounded_nested_followups(tmp_path):
    async def scenario():
        model = Script(*([FINISH] * (1 + MAX_FOLLOWUPS)))
        o = setup(tmp_path, model)
        o.control.execution = "auto"
        lead = o.scheduler.create("main", Branch(mode="review", task="Lead", tools=[]))
        node = await finish(o, parent=lead.id)
        args = {"id": node.id, "instructions": "Follow up"}
        assert not (await o.ws.execute("resume_agent", args))["ok"]
        await o.close()
        o = setup(tmp_path, model, resume=True)
        o.control.execution = "auto"
        view = o.workspace(o.scheduler.nodes[lead.id])
        for i in range(MAX_FOLLOWUPS + 1):
            args["instructions"] = f"Check case {i}"
            result = await view.execute("resume_agent", args, readonly=True)
            assert result["ok"] == (i < MAX_FOLLOWUPS), result
        assert o.scheduler.created == 2 and not model.steps
        assert not o.subtask_ledger(lead.id)["items"][0].get("followup")
        await o.close()

    asyncio.run(scenario())


def test_simultaneous_and_cancelled_followup(tmp_path):
    async def scenario():
        started = asyncio.Event()

        class Model(Script):
            async def __call__(self, messages, schema, effort):
                if not self.steps:
                    started.set()
                    await asyncio.Event().wait()
                return await super().__call__(messages, schema, effort)

        o = setup(tmp_path, Model(FINISH))
        o.control.execution = "auto"
        node = await finish(o)
        args = {"id": node.id, "instructions": "Another issue"}
        task = asyncio.create_task(o.ws.execute("resume_agent", args))
        await asyncio.wait_for(started.wait(), 2)
        assert not (await o.ws.execute("resume_agent", args))["ok"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert node.status == "interrupted" and not o.control._inflight
        saved = json.loads((o.ws.directory / "minds.json").read_text())
        assert saved[-1]["status"] == "interrupted"
        await o.close()

    asyncio.run(scenario())


def test_release_is_terminal_and_does_not_refund_creation_budget(tmp_path):
    async def scenario():
        (tmp_path / "api.txt").write_text("exclusive end")
        model = Script(tool("read", path="api.txt"), FINISH)
        o = setup(tmp_path, model, max_nodes=2)
        o.control.execution = "auto"
        node = await finish(o)
        args = {"action": "release", "id": node.id}
        evidence = node.memory.evidence[-1]
        assert node.memory.reads
        assert (await o.ws.execute("context", args))["ok"]
        assert (
            node.status == "released"
            and not node.memory.reads
            and not node.memory.observations
        )
        assert (
            node.memory.summary == "done"
            and (o.ws.directory / f"{evidence}.json").exists()
        )
        assert node.id not in o.readviews and node.workspace is None
        assert not (await o.ws.execute("context", args))["ok"]
        with pytest.raises(ValueError):
            o.scheduler.switch(node.id, "reason")
        with pytest.raises(ValueError):
            o.control.post("change", target=node.id)
        await o.close()
        o = setup(tmp_path, model, resume=True, max_nodes=2)
        o.control.execution = "auto"
        assert not o.scheduler.remaining
        assert o.scheduler.nodes[node.id].status == "released"
        assert not (
            await o.ws.execute(
                "resume_agent", {"id": node.id, "instructions": "Follow up"}
            )
        )["ok"]
        await o.close()

    asyncio.run(scenario())


def test_subtree_releases_bottom_up_and_only_via_owner(tmp_path):
    async def scenario():
        o = setup(tmp_path, Script(FINISH, FINISH))
        o.control.execution = "auto"
        top = await finish(o, tools=["read", "context", "resume_agent"])
        leaf = await finish(o, parent=top.id)
        top_args = {"action": "release", "id": top.id}
        leaf_args = {"action": "release", "id": leaf.id}
        assert not (await o.ws.execute("context", top_args))["ok"]
        assert not (await o.ws.execute("context", leaf_args))["ok"]
        assert (await o.workspace(top).execute("context", leaf_args))["ok"]
        assert (await o.ws.execute("context", top_args))["ok"]
        await o.close()

    asyncio.run(scenario())


def test_followup_with_writable_siblings_cannot_gain_permissions(tmp_path):
    async def scenario():
        o = setup(tmp_path, Script(FINISH, FINISH), isolated_writes=True)
        o.control.execution = "auto"
        node = await finish(o)
        assert "check" in node.ceiling and "check" not in node.tools
        result = await o.ws.execute(
            "resume_agent", {"id": node.id, "instructions": "Explain a boundary"}
        )
        assert result["ok"] and node.ceiling == {"read"}
        assert node.id not in o.branches.snapshots
        await o.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("same", [True, False])
def test_auto_memory_matches_the_relevant_read_policy(same):
    from experiments.worker_lifecycle.replay import trial

    async def scenario():
        fresh = await trial(same, "fresh")
        keep = await trial(same, "keep")
        summary = await trial(same, "summary")
        auto = await trial(same, "auto")
        assert fresh["reads"] == 1 and fresh["calls"] == 2
        assert auto["reads"] == int(not same) and auto["calls"] == 1 + int(not same)
        assert auto["reads"] == (keep if same else summary)["reads"]
        if not same:
            assert auto["input_bytes"] < keep["input_bytes"]

    asyncio.run(scenario())


def test_drop_tool_forgets_only_session_helpers(tmp_path):
    from test_project_tools import SPEC

    from src.coding.project_tools import ProjectTools

    async def scenario():
        o = setup(tmp_path)
        o.control.execution = "auto"
        tools = o.ws.project_tools = ProjectTools(tmp_path, "session")
        tools.items["twice"] = SPEC
        tools.used.add("twice")
        tools.after_check(True)
        tools.attempts = 1
        args = {"action": "drop_tool", "id": "twice"}
        tools.carried = frozenset({"twice"})
        assert not (await o.ws.execute("context", args))["ok"]
        tools.carried = frozenset()
        o.control.execution = "plan"
        assert not (await o.ws.execute("context", args))["ok"]
        o.control.execution = "auto"
        assert (await o.ws.execute("context", args))["ok"]
        assert not (tools.items or tools.checked or tools.used)
        assert tools.attempts == 1 and tools.events[-1]["action"] == "drop_tool"
        assert not (await o.ws.execute("context", args))["ok"]
        await o.close()

    asyncio.run(scenario())


def test_private_helper_release_does_not_touch_parent(tmp_path):
    from test_project_tools import SPEC

    from src.coding.project_tools import ProjectTools

    async def scenario():
        o = setup(tmp_path)
        o.control.execution = "auto"
        o.ws.project_tools = ProjectTools(tmp_path, "session")
        o.ws.project_tools.items["twice"] = SPEC
        o.scheduler.worker_tools = frozenset({"make_tool", "use_tool"})
        o.scheduler.nodes["main"].ceiling |= o.scheduler.worker_tools
        n = o.scheduler.create(
            "main",
            Branch(mode="inspect", task="Review code", tools=["context", "make_tool"]),
        )
        view = o.workspace(n)
        local = view.project_tools
        assert local is not o.ws.project_tools
        local.items["twice"] = SPEC
        assert (
            await view.execute(
                "context", {"action": "drop_tool", "id": "twice"}, readonly=True
            )
        )["ok"]
        assert not local.items and o.ws.project_tools.items["twice"] == SPEC
        await o.close()

    asyncio.run(scenario())


def test_real_helper_replacement_requires_fresh_validation(tmp_path):
    from test_project_tools import SPEC

    from src.coding.harness import Workspace
    from src.coding.project_tools import ProjectTools

    async def scenario():
        import importlib.util
        import shutil
        import sys

        if not importlib.util.find_spec("quickjs") or not shutil.which(
            "sandbox-exec" if sys.platform == "darwin" else "bwrap"
        ):
            pytest.skip("Optional JavaScript sandbox unavailable")
        ws = Workspace(tmp_path, tmp_path / ".sea", {})
        reg = ws.project_tools = ProjectTools(tmp_path, "session")
        try:
            assert (await ws.execute("make_tool", SPEC))["ok"]
            assert (await ws.execute("use_tool", {"name": "twice", "data": 9}))[
                "output"
            ] == "18"
            reg.after_check(True)
            assert reg.checked == {"twice"}
            assert (
                await ws.execute("context", {"action": "drop_tool", "id": "twice"})
            )["ok"]
            assert not (await ws.execute("use_tool", {"name": "twice", "data": 9}))[
                "ok"
            ]
            broken = dict(SPEC, code="function solve(data){return data*3}")
            assert not (await ws.execute("make_tool", broken))["ok"]
            assert (await ws.execute("make_tool", SPEC))["ok"]
            assert not reg.used and not reg.checked and reg.attempts == 3
        finally:
            ws._scratch.cleanup()

    asyncio.run(scenario())
