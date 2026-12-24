"""Integration with real workspaces, the actor scheduler and a local in-memory MCP server."""

import asyncio
from src.runtime import hitl, run_context
from types import SimpleNamespace as NS
import pytest
from test_cognitive_orchestration import setup
from test_project_tools import SPEC, CALL, vm
from src.coding.decision import Branch
from src.coding.orchestration import Orchestrator
from src.coding.project_tools import ProjectTools
from src.coding.resources import Resource, Resources
from src.harness.verification import totality
from src.harness.adaptation import Adaptation
from src.harness.probes import probe


def child(o, parent="main", context="auto", mode="review"):
    return o.scheduler.create(
        parent, Branch(task="check design", mode=mode, context=context, tools=[])
    )


def test_addressed_notes_versioning_and_visibility(tmp_path):
    o = setup(tmp_path, channels=True)
    chan = o.scheduler.channels
    a, b = child(o), child(o)
    x, y = child(o, a.id), child(o, b.id)
    blind = child(o, b.id, "isolated")
    ws = o.workspace(x)
    dst = o.workspace(y)
    q = dict(
        action="note",
        audience="subtree",
        root=b.id,
        text="Which design?",
        kind="question",
    )
    ack = chan.change(ws, q)
    assert ack["recipients"] == 3
    assert not chan.packet(a, o.workspace(a))
    assert not chan.packet(blind, o.workspace(blind))
    assert not chan.packet(o.scheduler.nodes["main"], o.ws)
    late = child(o, b.id)
    assert not chan.packet(late, o.workspace(late))
    packet = {}
    sent = chan.inject(y, dst, packet)
    assert sent[0]["author"] == x.id and chan.current(dst, sent)
    edit = dict(action="revise", version=1, id=ack["id"], text="Where is the design?")
    with pytest.raises(ValueError):
        chan.change(dst, edit)
    with pytest.raises(ValueError):
        chan.change(ws, edit | dict(root="main"))
    chan.change(ws, edit)
    assert not chan.current(dst, sent)
    with pytest.raises(ValueError):
        chan.change(ws, edit)
    live = chan.packet(y, dst)
    assert live[0]["version"] == 2
    chan.change(ws, dict(action="withdraw", id=ack["id"], version=2))
    assert not chan.current(dst, live) and not chan.packet(y, dst)
    with pytest.raises(ValueError):
        chan.change(o.workspace(blind), q)
    with pytest.raises(ValueError):
        chan.change(ws, q | dict(root=blind.id))
    assert (
        chan.change(o.workspace(blind), dict(action="note", text="private"))[
            "recipients"
        ]
        == 1
    )
    assert not chan.packet(b, o.workspace(b))


def test_negative_note_depends_on_actual_evidence(tmp_path):
    o = setup(tmp_path, channels=True)
    chan = o.scheduler.channels
    a = child(o)
    q = dict(
        action="note",
        text="Test failed",
        audience="actor",
        root="parent",
        kind="negative",
    )
    with pytest.raises(ValueError):
        chan.change(o.workspace(a), q)
    eid = o.ws.record(dict(ok=False, output="failure"))
    with pytest.raises(ValueError):
        chan.change(o.workspace(a), q | dict(evidence=[eid]))
    a.memory.evidence.append(eid)
    chan.change(o.workspace(a), q | dict(evidence=[eid]))
    p = chan.packet(o.scheduler.nodes["main"], o.ws)
    assert p[0]["kind"] == "negative"
    (o.ws.directory / (eid + ".json")).write_text("{}")
    assert not chan.current(o.ws, p) and not chan.packet(
        o.scheduler.nodes["main"], o.ws
    )


@vm
def test_worker_helpers_are_private(tmp_path):
    async def run():
        o = setup(tmp_path)
        o.ws.project_tools = ProjectTools(tmp_path, "session")
        o.control.execution = "auto"
        o = Orchestrator(o.harness, o.ws, o.supervisor, {"worker_tools": True})
        a, b = child(o, context="isolated"), child(o)
        w = o.workspace(a)
        assert "make_tool" in a.tools
        r = await w.execute("make_tool", SPEC, readonly=True)
        assert r["ok"], r
        r = await w.execute("use_tool", CALL, readonly=True)
        assert r["ok"] and "8" in r["output"]
        assert not (await o.workspace(b).execute("use_tool", CALL, readonly=True))["ok"]
        assert not (await o.ws.execute("use_tool", CALL))["ok"]
        o.control.execution = "plan"
        assert not (await w.execute("use_tool", CALL, readonly=True))["ok"]

    with run_context.request_scope("helpers", "test"):
        hitl.set_work_mode("auto")
        asyncio.run(run())


def test_mcp_aliases_in_memory(tmp_path):
    pytest.importorskip("mcp")
    from mcp.server.fastmcp import FastMCP
    from mcp.shared.memory import create_connected_server_and_client_session as link

    async def run():
        o = setup(tmp_path)
        o.scheduler.switch("main", "research")
        o.ws.allow_web = True
        hits = []
        server = FastMCP("Docs")

        @server.resource("docs://manual/page")
        def page() -> str:
            hits.append(1)
            return "manual text"

        async with link(server) as session:
            o.resources = Resources(
                {"manual": Resource(session, "docs://manual/page", "Manual")}, limit=1
            )
            args = dict(action="resource", id="manual")
            result = await o.ws.execute("context", args)
            assert result["ok"] and "manual text" in result["output"], result
            assert (await o.ws.execute("context", args))["cached"] and hits == [1]
            for bad in (args | dict(uri="unknown"), args | dict(id="other")):
                with pytest.raises(ValueError):
                    await o.resources.read(o.ws, bad)
            with pytest.raises(ValueError):
                await o.resources.read(
                    o.workspace(child(o, context="isolated", mode="research")), args
                )
            o.ws.allow_web = False
            with pytest.raises(ValueError):
                await o.resources.read(o.ws, args)

    asyncio.run(run())


def test_exploration_and_abstention(tmp_path):
    o = setup(
        tmp_path,
        adaptive_harnesses=True,
        node_harnesses={
            "rebuild": dict(modes=["repair"], effort="medium"),
            "local": dict(modes=["repair"], effort="low"),
        },
    )
    o.ws.checks = {"unit": ["cmd"]}
    o.harness.swarm_graph = NS(path=tmp_path / "graph.json", damaged=False)
    budget = NS(packet=lambda: {"remaining": 50000}, auxiliary_left=3)
    o.policy = NS(budget=budget)
    s = NS(
        o=o,
        proof_block=False,
        proof_prefix=None,
        checks=["unit"],
        family="general",
        expected=None,
        record=lambda *a, **kw: None,
        path="app.py",
        epoch=(o.control.version(), o.scheduler.nodes["main"].generation, 0),
        disputed=lambda *a: False,
        verification=None,
        materialize=lambda x: x,
    )
    a = Adaptation(s)
    b = Branch(mode="repair", task="test", tools=[])
    diag = {"failure": "AssertionError"}
    chosen, c = a.choose("main", b, diag)
    assert chosen.harness == "rebuild"
    assert a.choose("main", b, diag)[0].harness == "native"
    assert a.choose("main", chosen, diag) == (chosen, None)
    budget.auxiliary_left = 1
    assert Adaptation(s).choose("main", b, diag)[0].harness == "local"
    a.actors["main"] = c
    a.outcome("main", "source", True)
    (tmp_path / s.path).write_text("source")
    o.ws.revision = o.ws.last_check_revision = o.ws.verified_revision = 1
    o.ws.passed = {"unit"}
    a.seal("source")
    a.confirm("unit", {"ok": True})
    assert not a.path.exists()
    s.verification = NS(
        current=lambda s: True,
        receipt=(s.path, o.ws.file_digest(s.path), (o.control.version(), 1)),
    )
    a.seal("source")
    a.confirm("unit", {"ok": True})
    assert Adaptation(s).stats[c.key]["rebuild"][:2] == [1, 1]


def test_total_domain_challenges():
    task = "def f(x) returns an integer\nf(x) accepts all nonempty integer lists."
    assert not totality(task.replace("all", "some"))
    laws = totality(task)
    assert 8 < len(laws[0].inputs) <= 16 and laws == totality(task)
    assert asyncio.run(probe("def f(x): return x[1]", laws)).failed
    assert asyncio.run(probe("def f(x): return x[0]", laws)).passed
    assert asyncio.run(probe("def f(x): assert len(x)<=6", laws)).failed


def test_disabled_extensions_do_not_inflate_default_tool_schema():
    from src.coding.native_tools import parameters

    p = parameters("context")["properties"]
    assert (
        "resource" not in p["action"]["enum"]
        and "note" not in p["action"]["enum"]
        and "audience" not in p
    )
    p = parameters("context", channels=True)["properties"]
    assert "resource" not in p["action"]["enum"] and "audience" in p


@vm
def test_worker_helper_real_turns(tmp_path, monkeypatch):
    from test_cognitive_orchestration import Model
    from src.coding.harness import CodingHarness

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    cfg = dict(
        model="small",
        planning="adaptive",
        learn=False,
        project_tools="session",
        max_turns=7,
        orchestration=dict(
            enabled=True,
            channels=True,
            worker_tools=True,
            local_slots=1,
            root_delegation_min_observations=0,
            decision={"max_calls": 0},
            critic={"enabled": False},
        ),
    )
    model = Model(
        dict(action="delegate", task="Compute twice four", role="review"),
        dict(action="tool", tool="make_tool", args=SPEC),
        dict(action="tool", tool="use_tool", args=CALL),
        dict(action="finish", summary="twice four is eight"),
        dict(action="finish", summary="eight"),
    )
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(asyncio.wait_for(engine.run("Check the twofold value"), 10))
    worker = engine.control.scheduler.nodes["mind-1"]
    assert [
        r["ok"]
        for r in worker.memory.observations
        if r.get("tool") in ("make_tool", "use_tool")
    ] == [True, True], worker.memory.observations
    assert "twice" in worker.workspace.project_tools.used
    assert not engine.workspace.project_tools.items
    assert result["status"] == "done"


def test_catalogue_keeps_valid_drafts_and_discards_changed_generation(
    tmp_path, monkeypatch
):
    from test_swarm_search import Script, run

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    cfg = dict(
        enabled=True,
        local_slots=2,
        max_nodes=5,
        max_depth=2,
        max_branches=2,
        decision={"max_calls": 0},
        allocation=dict(
            enabled=True, max_model_calls=10, integration_calls=5, consult_after=0
        ),
        adaptive_harnesses=True,
        node_harnesses={"builder": dict(modes=["repair", "reason"], effort="medium")},
    )
    model = Script(proposals=["pass"] * 5)
    _, r = run(tmp_path / "healthy", model, orchestration=cfg, swarm_policy="recursive")
    assert any(e["kind"] == "harness-choice" for e in r["swarm_search"])
    assert not any(e["kind"] == "unavailable" for e in r["swarm_search"])
    assert r["status"] == "done"

    from src.coding.minds import MindScheduler

    call = MindScheduler.call

    async def changed(self, node, factory):
        result = await call(self, node, factory)
        if node.id != "main":
            node.generation += 1
        return result

    monkeypatch.setattr(MindScheduler, "call", changed)
    _, r = run(
        tmp_path / "stale",
        Script(proposals=["pass"] * 5),
        orchestration=cfg,
        swarm_policy="recursive",
    )
    assert any(
        e["kind"] == "unavailable" and e["status"] == "interrupted"
        for e in r["swarm_search"]
    )
    assert (tmp_path / "stale" / "answer.txt").read_text() != "pass"


def test_explicit_purity_and_negative_witness():
    signature = "def f(x) returns an integer\nf(x) accepts all nonempty integer lists."
    mutant = "def f(x): x.append(7);return sum(x)"
    assert not asyncio.run(probe(mutant, totality(signature))).failed
    checks = totality("No input mutation.\n" + signature)
    report = asyncio.run(probe(mutant, checks))
    assert report.failed and "unchanged" in report.witnesses[0]


def test_note_resume_and_corruption(tmp_path):
    import json

    o = setup(tmp_path, channels=True)
    chan = o.scheduler.channels
    chan.change(o.ws, dict(action="note", text="private"))
    o.scheduler.persist()
    restarted = setup(tmp_path, channels=True, resume=True)
    restored = restarted.scheduler.channels
    assert (
        restored.packet(restarted.scheduler.nodes["main"], restarted.ws)[0]["text"]
        == "private"
    )
    data = restored.read()
    data[0]["recipients"] = ["main", "mind-1"]
    restored.path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        restored.change(restarted.ws, dict(action="note", text="replace"))
    assert json.loads(restored.path.read_text()) == data


def test_withdrawal_during_real_generation_suppresses_action(tmp_path, monkeypatch):
    from src.coding.harness import CodingHarness
    import json

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Writer:
        n = 0

        async def __call__(self, messages, schema, effort):
            self.n += 1
            if self.n == 1:
                return schema.model_validate(
                    dict(
                        action="tool",
                        tool="context",
                        args=dict(action="note", text="planning"),
                    )
                )
            ctx = json.loads(messages[-1]["content"])
            if self.n == 2:
                note = ctx["untrusted_notes"][0]
                engine.control.scheduler.channels.change(
                    engine.workspace,
                    dict(action="withdraw", id=note["id"], version=note["version"]),
                )
                return schema.model_validate(
                    dict(
                        action="tool",
                        tool="write",
                        args=dict(path="obsolete.py", content="oops"),
                    )
                )
            assert "untrusted_notes" not in ctx
            return schema.model_validate(dict(action="finish", summary="fresh"))

    engine = CodingHarness(
        tmp_path,
        model=Writer(),
        config=dict(
            model="small",
            max_turns=5,
            planning="adaptive",
            learn=False,
            orchestration=dict(
                enabled=True,
                channels=True,
                decision={"max_calls": 0},
                critic={"enabled": False},
            ),
        ),
    )
    r = asyncio.run(engine.run("Consider options"))
    assert not (tmp_path / "obsolete.py").exists() and r["final_answer"] == "fresh"


@vm
def test_two_recursive_groups_share_result_on_one_slot():
    from experiments.collective_runtime.demo import demo

    result = asyncio.run(demo())
    assert result["answer"] == "confirmed 14"
    assert result["calls"] == 0 and len(result["actors"]) == 5


def test_resource_in_flight_revocation(tmp_path):
    async def run():
        o = setup(tmp_path)
        o.scheduler.switch("main", "research")
        o.ws.allow_web = True

        class Server:
            async def read_resource(self, uri):
                o.scheduler.switch("main", "plan")
                return NS(contents=[NS(uri=uri, text="no longer permitted")])

        o.resources = Resources(
            {"a": Resource(Server(), "docs://book/part", "reference")}
        )
        with pytest.raises(ValueError, match="superseded"):
            await o.resources.read(o.ws, dict(action="resource", id="a"))
        assert not o.resources.cache and o.resources.remaining == 3

    asyncio.run(run())
