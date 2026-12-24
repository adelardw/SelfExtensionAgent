import asyncio
import io
import json
import sys
from types import SimpleNamespace as NS

import pytest
from test_cognitive_orchestration import Model, setup

from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Turn
from src.coding.model import OutputBudgetExceeded
from src.coding.node_harness import Registry
from src.coding.orchestration import scoped_schema
from src.coding.task_router import serve
from src.runtime import hitl

CATALOG = {
    "group": {
        "tools": ["read", "math", "share"],
        "width": 2,
        "turns": 4,
        "context_bytes": 2400,
        "children": ["reader", "group", "blind"],
        "strategy": "Use a small distinguishing check.",
    },
    "reader": {
        "driver": "js",
        "tools": ["read", "share"],
        "program": """function solve(d) {
      if (!d.observations.length) return {action:"tool",tool:"read",args:{path:"fact.py"}};
      return {action:"finish",summary:JSON.stringify(d.observations).includes("VALUE=37")?"found 37":"missing"};
    }""",
    },
    "blind": {
        "context": "isolated",
        "tools": ["math", "read"],
        "effort": "low",
        "width": 1,
    },
    "outsider": {"tools": ["write"]},
}


def branch(**opts):
    return Branch(mode="review", task="narrow check", tools=[], **opts)


def test_composition_restrictions_and_checkpoint(tmp_path):
    cfg = {"node_harnesses": CATALOG, "max_depth": 4, "isolated_writes": True}
    parent = setup(tmp_path, **cfg).scheduler
    parent.nodes["main"].memory.summary = "parent private"
    a = parent.create(
        "main", branch(subswarm="group", harness="reader", context="shared")
    )
    assert a.binding.agent == "reader" and a.binding.group == "group"
    assert a.memory.inherited["parent_summary"] == "parent private"
    a.memory.summary = "worker private"
    b = parent.create(a.id, branch(harness="blind", context="shared"))
    c = parent.create(b.id, branch(harness="reader", context="shared"))
    assert b.binding.width == c.binding.width == 1 and b.binding.effort == "low"
    assert c.binding.context_bytes == 2400 and c.binding.turns == 4
    assert b.context == c.context == "isolated"
    assert all("parent_summary" not in n.memory.inherited for n in (b, c))
    parent.switch(c.id, "implement")
    assert set(c.tools) == {"read"}
    with pytest.raises(ValueError):
        parent.create(a.id, branch(harness="outsider"))
    assert parent.created == 3
    retained = setup(tmp_path, resume=True, **cfg).scheduler
    assert retained.nodes[c.id].binding == c.binding
    with pytest.raises(ValueError, match="catalogue"):
        setup(tmp_path, resume=True, node_harnesses={"other": {}})


def test_choice_cannot_extend_schema():
    menu = ("group", "reader")
    schema = scoped_schema(Turn, {"read"}, harnesses=menu)
    msg = {
        "action": "delegate",
        "role": "review",
        "task": "audit",
        "subswarm": "group",
        "branches": [{"mode": "review", "task": "check", "harness": "reader"}],
    }
    assert schema.model_validate(msg).branches[0].harness == "reader"
    for other in [
        scoped_schema(Turn, {"read"}),
        scoped_schema(Turn, {"read"}, harnesses=("group",)),
    ]:
        with pytest.raises(ValueError):
            other.model_validate(msg)
    with pytest.raises(ValueError):
        Registry({"node_harnesses": {"shell": {"driver": "shell"}}})


def test_js_driver_uses_existing_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "fact.py").write_text("VALUE=37\n")
    model = Model()
    o = setup(
        tmp_path,
        model,
        node_harnesses=CATALOG,
        same_model=True,
        decision={"max_calls": 0},
        critic={"enabled": False},
        root_delegation_min_observations=0,
    )
    o.control.execution = "auto"
    turn = Turn(
        action="delegate",
        task="find constant",
        role="review",
        subswarm="group",
        branches=[{"mode": "review", "task": "Check value", "harness": "reader"}],
    )
    rows = asyncio.run(o.dispatch(turn))
    assert rows[0]["status"] == "done" and rows[0]["summary"] == "found 37", rows
    assert not model.requests
    assert o.supervisor.tool_counts["mind-1"] == {"read": 1}


def test_js_driver_is_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    o = setup(
        tmp_path,
        node_harnesses={
            "bad": {
                "driver": "js",
                "turns": 1,
                "tools": ["read"],
                "program": 'function solve(d){return {action:"tool",tool:"write",args:{path:"no.txt",content:"x"}}}',
            }
        },
    )
    o.control.execution = "auto"
    n = o.scheduler.create("main", branch(harness="bad"))
    asyncio.run(o.run_mind(n))
    assert not (tmp_path / "no.txt").exists()
    assert any(e["kind"] == "driver-rejected" for e in o.supervisor.events)


def test_router_operates_real_harness(tmp_path, monkeypatch, capsys):
    from src.coding import model

    root = tmp_path / "repo"
    root.mkdir()
    engine = Model({"action": "finish", "summary": "from worker"})
    monkeypatch.setattr(model, "build_local_model", lambda cfg: engine)
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            '{"op":"submit","id":"a","text":"Say hello"}\n{"op":"drain"}\n{"op":"result","id":"a"}\n'
        ),
    )
    opts = NS(
        root=root,
        router_project=[],
        plan=False,
        reasoning="auto",
        router_slots=1,
        router_state=tmp_path / "data",
    )
    asyncio.run(serve(opts, {"planning": "adaptive", "max_turns": 1, "learn": False}))
    response = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert engine.requests and response["answer"] == "from worker", response


def test_truncated_first_write_restarts_from_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Truncated(Model):
        async def __call__(self, messages, schema, effort):
            self.requests.append(messages)
            if len(self.requests) == 1:
                raise OutputBudgetExceeded(
                    {"reasoning_tokens": 0}, "NEVER_REPLAY_PARTIAL"
                )
            assert "NEVER_REPLAY_PARTIAL" not in str(messages)
            raise OutputBudgetExceeded({"reasoning_tokens": 0})

    m = Truncated()
    cfg = {
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "max_turns": 6,
        "checks": {"unit": ["test"]},
        "required_checks": ["unit"],
        "orchestration": {"enabled": True, "allocation": {"enabled": True}},
    }
    result = asyncio.run(
        CodingHarness(tmp_path, config=cfg, model=m).run("Create output.txt")
    )
    assert len(m.requests) == 2 and "fresh, compact" in str(m.requests[1])
    assert result["status"] == "paused" and not (tmp_path / "output.txt").exists()


def test_custom_root_nested_js_single_slot(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "fact.py").write_text("VALUE=37\n")
    catalog = {
        **CATALOG,
        "lead": {
            "driver": "js",
            "tools": ["read"],
            "program": """function solve(d){
        if(!d.observations.length)return {action:"delegate",task:"recover fact",role:"review",subswarm:"group",
            branches:[{mode:"review",harness:"reader",task:"inspect value"}]};
        return {action:"finish",summary:JSON.stringify(d.observations).includes("found 37")?"joined 37":"missing"};
    }""",
        },
    }
    cfg = {
        "model": "small",
        "planning": "adaptive",
        "learn": False,
        "max_turns": 4,
        "orchestration": {
            "enabled": True,
            "local_slots": 1,
            "node_harnesses": catalog,
            "root_harness": "lead",
            "root_delegation_min_observations": 0,
            "decision": {"max_calls": 0},
            "critic": {"enabled": False},
        },
    }
    model = Model()
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(asyncio.wait_for(engine.run("Find value"), 10))
    assert not model.requests
    assert result["status"] == "done" and result["final_answer"] == "joined 37", result[
        "final_answer"
    ]
    assert engine.control.scheduler.nodes["mind-1"].binding.agent == "reader"
