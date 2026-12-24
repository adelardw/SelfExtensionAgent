import asyncio
import json

import pytest

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.coding.swarm_compose import witness_plans
from src.coding.swarm_graph import SwarmGraph
from src.runtime import hitl

STEPS = {
    "final": {"outputs": ["out.bin"], "needs": ["join"]},
    "join": {"outputs": ["joined.py"], "inputs": ["right.py", "left.py"]},
    "left": {"outputs": ["left.py"], "inputs": ["data.csv"]},
    "right": {"outputs": ["right.py"]},
}


def make_graph(root, sid="one", steps=STEPS, mode="project", resume=False):
    directory = root / ".sea" / "coding" / sid
    directory.mkdir(exist_ok=True, parents=True)
    ws = Workspace(root, directory, {k: ["test", k + ".test"] for k in STEPS})
    return SwarmGraph(
        ws, {"swarm_steps": steps, "swarm_memory": mode}, set(ws.checks), resume=resume
    )


def commit(g, name, ok=True, **kw):
    ws = g.ws
    ticket = g.begin({"name": name}, {}, "", 0)
    result = {"ok": ok, "output": "not for the index", **kw}
    ws.passed.add(name)
    ws.verified_revision = ws.revision
    eid = ws.record(result)
    g.end(ticket, result, eid, 0)
    return eid


def seed(root):
    for path in (
        "data.csv",
        "left.py",
        "right.py",
        "joined.py",
        "out.bin",
        "left.test",
    ):
        (root / path).write_text('def public(x): return "private body"\n')


def test_diamond_reuse_and_transitive_invalidation(tmp_path):
    seed(tmp_path)
    g = make_graph(tmp_path)
    assert g.begin({"name": "join"}, {}, "", 0) is None
    assert {r["check"] for r in g.packet("task")["ready"]} == {"left", "right"}
    for n in ("left", "right", "join", "final"):
        commit(g, n)
    commit(g, "left")
    assert len(g.promoted) == 4
    other = make_graph(tmp_path, "two")
    packet = other.packet("out.bin")
    assert len(packet["checked"][2]["needs"]) == 2
    assert [c["check"] for c in packet["checked"]] == ["left", "right", "join", "final"]
    assert packet["checked"][0]["outputs"] == {"left.py": ["public(x)"]}
    assert "private body" not in json.dumps(packet) + g.path.read_text()
    assert "not for the index" not in g.path.read_text()
    assert not other.ws.passed and other.ws.verified_revision == -1
    assert other.target("out.bin") == "final"
    (tmp_path / "data.csv").write_text("new data")
    assert not other.current(packet)
    assert set(g.lost_checks()) == {"left", "join", "final"}
    assert other.target("out.bin") is None
    assert [c["check"] for c in other.packet("task")["checked"]] == ["right"]
    assert other.report()["stale"] == 3
    commit(other, "left")
    assert [n["name"] for n in other.nodes] == ["right", "left"]
    assert other.target("joined.py") == "join"
    assert other.packet("task", limit=30) == {}


@pytest.mark.parametrize("change", ["receipt", "command", "test", "failure", "spec"])
def test_changes_revoke_only_descendants(tmp_path, change):
    seed(tmp_path)
    g = make_graph(tmp_path)
    for k in ("left", "right", "join", "final"):
        commit(g, k)
    if change == "receipt":
        (g.ws.directory / "1.json").write_text("{}")
    if change == "command":
        g.ws.checks["left"].append("--new")
    if change == "test":
        (tmp_path / "left.test").write_text("updated")
    if change == "failure":
        commit(g, "left", ok=False)
    if change == "spec":
        g.plan["left"]["inputs"] = []
    assert [n["name"] for n in g.valid().values()] == ["right"]


@pytest.mark.parametrize(
    "scenario",
    ["mutation", "steering", "denied", "unrecorded", "nopass", "revision", "network"],
)
def test_promotion_requires_same_checked_state(tmp_path, scenario):
    seed(tmp_path)
    g = make_graph(tmp_path)
    t = g.begin({"name": "left", "network": scenario == "network"}, {}, "", 0)
    if scenario == "mutation":
        (tmp_path / "data.csv").write_text("a")
    if scenario == "revision":
        g.ws.revision += 1
    if scenario != "nopass":
        g.ws.passed.add("left")
    g.ws.verified_revision = g.ws.revision
    result = {"ok": True, "denied": scenario == "denied"}
    eid = g.ws.record({} if scenario == "unrecorded" else result)
    g.end(t, result, eid, int(scenario == "steering"))
    assert not g.nodes and not g.path.exists()
    if scenario == "mutation":
        assert "left" not in g.ws.passed


@pytest.mark.parametrize(
    "bad",
    [
        {"left": {"outputs": ["a"], "needs": ["right"]}},
        {
            "left": {"outputs": ["a"], "inputs": ["b"]},
            "right": {"outputs": ["b"], "inputs": ["a"]},
        },
        {"left": {"outputs": ["a"]}, "right": {"outputs": ["a"]}},
        {"left": {"outputs": ["../a"]}},
        {"left": {"outputs": [".env"]}},
        {"unknown": {"outputs": ["a"]}},
    ],
)
def test_bad_plan(tmp_path, bad):
    with pytest.raises(ValueError):
        make_graph(tmp_path, steps=bad)


def test_project_and_session(tmp_path):
    seed(tmp_path)
    g = make_graph(tmp_path, mode="session")
    commit(g, "left")
    assert not make_graph(tmp_path, "two", mode="session").nodes
    assert not make_graph(tmp_path).nodes
    assert make_graph(tmp_path, mode="session", resume=True).valid()
    g = make_graph(tmp_path)
    before = make_graph(tmp_path, "three")
    commit(g, "left")
    commit(before, "right")
    assert before.damaged
    assert len(make_graph(tmp_path).nodes) == 1
    g.path.write_text("broken")
    other = make_graph(tmp_path, "four")
    assert other.damaged and not other.packet("left.py")
    commit(other, "right")
    assert g.path.read_text() == "broken"


def test_automatic_python_chain_and_bounded_selection(tmp_path):
    for i in range(9):
        name = f"part{i}.py"
        (tmp_path / name).write_text(
            (f"from part{i - 1} import run\n" if i else "") + "def run(x): return x\n"
        )
        g = make_graph(tmp_path, str(i), {})
        g.ws.changed.add(name)
        commit(g, "left")
        assert len(g.nodes) == i + 1
        assert len(g.nodes[-1]["needs"]) == int(i > 0)
    packet = g.packet("reuse part8.py", limit=650)
    assert packet["partial"] and len(json.dumps(packet).encode()) <= 650
    assert packet["checked"][-1]["outputs"] == {"part8.py": ["run(x)"]}
    commit(g, "right")
    assert len(g.nodes) == 10
    (tmp_path / "part0.py").write_text("changed")
    assert not g.valid()


def test_witness_rules_use_signatures():
    rules = (
        "theorem A.pick (p : P) (h : Good p) : ∃ w, Holds p w ∧ Value w\n"
        "theorem B.lift (w : Thing) (h : Value w) : Better w"
    )
    goal = "theorem goal (p : P) (h : Good p) : ∃ w, Holds p w ∧ Better w := by"
    ((used, body),) = witness_plans(rules, goal)
    assert (
        used == ("A.pick", "B.lift") and "A.pick p h" in body and "apply B.lift" in body
    )
    assert not list(witness_plans(rules, goal.replace("∃", "∀")))
    assert not list(witness_plans(rules, goal.replace("Better", "Unrelated")))


class Lab(Workspace):
    async def preview_candidate(self, name, path, source):
        self.previews = getattr(self, "previews", []) + [(name, path)]
        return {"ok": f"def {name}(): return 1" in source, "output": name + " failed"}

    async def snapshot_check(self, name, network=False):
        path = self.root / (
            "answer.py" if (self.root / "answer.py").exists() else name + ".py"
        )
        return {
            "ok": path.is_file() and f"def {name}(): return 1" in path.read_text(),
            "output": "real check",
        }


class Script:
    def __init__(self, actions, proposals=()):
        self.actions = iter(actions)
        self.proposals = iter(proposals)
        self.packets = []
        self.branches = []

    def usage(self):
        return {"tokens": 0, "calls": len(self.packets) + len(self.branches)}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        packet = json.loads(messages[-1]["content"])
        if _active.get() != "main":
            self.branches.append(packet)
            return schema(content=next(self.proposals))
        self.packets.append(packet)
        action = next(self.actions, None)
        if not action:
            return schema.model_validate({"action": "finish", "summary": "finished"})
        tool, args = action
        return schema.model_validate({"action": "tool", "tool": tool, "args": args})


def run(root, model, names, query, sid="one", **kw):
    config = {
        "model": "tiny",
        "planning": "adaptive",
        "required_checks": list(names),
        "checks": {k: [k] for k in names},
        "max_turns": 10,
        "swarm_search": "adaptive",
        "max_delegates": 3,
        "swarm_memory": "project",
        "learn": False,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "local_slots": 3,
            "max_nodes": 8,
            "max_depth": 3,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 20,
                "integration_calls": 6,
                "consult_after": 0,
            },
        },
    }
    config.update(kw)
    engine = CodingHarness(root, model=model, config=config, workspace_factory=Lab)
    return engine, asyncio.run(engine.run(query, session_id=sid))


def write(name, source):
    return "write", {"path": name + ".py", "content": source}


def check(k):
    return "check", {"name": k}


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_stages_guide_reuse_but_do_not_pass_final_gate(tmp_path):
    plan = {"a": {"outputs": ["a.py"]}, "b": {"outputs": ["b.py"], "inputs": ["a.py"]}}
    model = Script(
        [
            write("a", "def a(): return 1"),
            check("a"),
            write("b", "from a import a\ndef b(): return 1"),
            check("b"),
            check("a"),
        ]
    )
    engine, r = run(
        tmp_path,
        model,
        "ab",
        "Create a.py and b.py and check both",
        swarm_steps=plan,
        bounded_build=True,
    )
    assert r["status"] == "done"
    assert engine.workspace.previews == [("a", "a.py"), ("b", "b.py")]
    assert model.packets[2]["swarm_graph"]["ready"][0]["check"] == "b"
    assert model.packets[4]["missing_checks"] == ["a"]
    assert r["swarm_graph"]["nodes"] == 2
    model = Script([check("b")])
    _, r = run(tmp_path, model, "b", "Verify b.py and check b", sid="two")
    assert model.packets[0]["missing_checks"] == ["b"]
    assert len(model.packets[0]["swarm_graph"]["checked"]) == 2
    assert r["status"] == "done"


@pytest.mark.parametrize(
    "kw", [{"swarm_memory": "off"}, {"swarm_search": "off"}, {"swarm_search": "flat"}]
)
def test_opt_out(tmp_path, kw):
    m = Script([write("a", "def a(): return 1"), check("a")], ["def a(): return 1"] * 3)
    engine, r = run(tmp_path, m, "a", "Create a.py and check it", **kw)
    assert engine.swarm_graph is None and "swarm_graph" not in r


def test_recursive_combination_rechecks_each_prefix(tmp_path):
    def draft(which):
        return "".join(f"def {k}(): return {int(k == which)}\n" for k in "abc")

    model = Script(
        [write("answer", draft("a")), check("a"), check("b"), check("c")],
        [draft("b"), draft("c"), draft("b")],
    )
    _engine, result = run(tmp_path, model, "abc", "Create answer.py and check it")
    mix = [e for e in result["swarm_search"] if e["kind"] == "crossover"]
    assert any(e["parent"].startswith("mix-") for e in mix)
    assert result["status"] == "done"
    assert result["checks_passed"] == list("abc")
    assert result["swarm_graph"]["nodes"] == 3
    assert all(
        f"def {k}(): return 1" in (tmp_path / "answer.py").read_text() for k in "abc"
    )


def test_session_restart_ignores_old_state_and_can_record_new_work(tmp_path):
    seed(tmp_path)
    g = make_graph(tmp_path, mode="session")
    commit(g, "left")
    g = make_graph(tmp_path, mode="session")
    assert not g.nodes
    commit(g, "right")
    assert [
        n["name"] for n in make_graph(tmp_path, mode="session", resume=True).nodes
    ] == ["right"]


def test_lean_relative_argv_and_verification_only_failure(tmp_path):
    g = make_graph(tmp_path, steps={})
    (tmp_path / "Base.lean").write_text("theorem ex : True := by trivial")
    g.ws.changed.add("Base.lean")
    g.ws.checks["left"][1] = "./Base.lean"
    g = SwarmGraph(g.ws, {}, set(g.ws.checks))
    commit(g, "left")
    assert g.packet("Use Base.lean")["checked"][0]["outputs"] == {"Base.lean": ["ex"]}
    g.ws.changed.clear()
    t = g.begin({"name": "left"}, {}, "Recheck Base.lean", 0)
    fail = {"ok": False}
    g.end(t, fail, g.ws.record(fail), 0)
    assert not g.nodes


def test_static_counterexample_hints_are_conservative():
    from src.coding.swarm_evidence import python_risks

    code = "def sum2(stream):\n for item in stream:\n  print(item)\n return sum(stream)"
    assert not python_risks(code, "Use a list")
    assert python_risks(code, "Use an iterator")
    assert not python_risks(
        code.replace(" for item", " stream=list(stream)\n for item"), "Use an iterator"
    )
    assert python_risks("if a <= b: return 0\nif a < b: raise ValueError", "bounds")
    assert not python_risks("if a == b: return 0\nif a < b: raise ValueError", "bounds")
    code = "def f(data):\n pos=0\n for x in data:\n  for y in x:\n   pos += 1\n   if y: break"
    assert python_risks(code, "rollback on failure")
    assert not python_risks(
        code.replace("pos += 1\n   if y: break", "if y:\n    pos += 1\n    break"),
        "rollback on failure",
    )


def test_risk_survives_transfer_without_saving_user_text(tmp_path):
    g = make_graph(tmp_path, steps={})
    (tmp_path / "stream.py").write_text(
        "def twice(data):\n for x in data: print(x)\n return tuple(data)"
    )
    g.ws.changed.add("stream.py")
    ticket = g.begin({"name": "left"}, {}, "Read the iterator for private-task-name", 0)
    result = {"ok": True}
    g.ws.passed.add("left")
    g.ws.verified_revision = 0
    g.end(ticket, result, g.ws.record(result), 0)
    assert "private-task-name" not in g.path.read_text()
    other = make_graph(tmp_path, "two", {})
    card = other.packet("Reuse stream.py")["checked"][0]
    assert "iterator" in card["review"][0] and not other.ws.passed


@pytest.mark.parametrize(
    "code,expect",
    [
        ('"raise TypeError"\nraise ValueError()', True),
        ('raise errors.TypeError("bad")', False),
        ("raise TypeError", False),
        ("return helper(x)", True),
    ],
)
def test_exception_review_hint(code, expect):
    from src.coding.swarm_evidence import python_risks

    assert (
        bool(python_risks(code, "Reject invalid argument types with TypeError."))
        == expect
    )
    assert not python_risks(code, "Describe TypeError in the documentation")


def test_review_changes_selection_without_granting_a_pass(tmp_path):
    candidate = "def a(): return 1\ndef consume(x): return x"
    checked = (
        "def a(): return 1\ndef consume(x):\n if not x: raise KeyError()\n return x"
    )
    model = Script([write("a", candidate), check("a")], [checked])
    _, result = run(
        tmp_path, model, "a", "Create a.py and raise KeyError on missing data"
    )
    assert result["status"] == "done"
    assert model.branches[0]["possible_issues"]
    assert (tmp_path / "a.py").read_text() == checked
    assert result["swarm_graph"]["recorded"] == 1


def test_request_receipt_tracks_only_complete_delivered_cards():
    from src.coding.harness import Turn
    from src.coding.request import fit_messages

    data = {
        "task": "solve",
        "swarm_graph": {"checked": [{"id": "g1", "outputs": {"x.py": ["x" * 1400]}}]},
    }
    messages = [{"role": "user", "content": json.dumps(data)}]
    assert fit_messages(messages, Turn, 64000, 128)[1]["swarm_graph"] == ["g1"]
    budget = len(json.dumps(Turn.model_json_schema()).encode()) + 512 + 128 + 1250
    packed, receipt = fit_messages(messages, Turn, budget, 128)
    assert receipt["swarm_graph"] == []
    assert json.loads(packed[-1]["content"]) == {"task": "solve"}


def test_inflight_dependency_change_discards_the_action(tmp_path):
    seed(tmp_path)
    graph = make_graph(tmp_path)
    commit(graph, "left")

    class Mutation(Script):
        async def __call__(self, messages, schema, effort):
            answer = await super().__call__(messages, schema, effort)
            if len(self.packets) == 1:
                assert self.packets[0]["swarm_graph"]["checked"]
                (tmp_path / "data.csv").write_text("new input")
            return answer

    model = Mutation(
        [write("a", "def stale(): return 42"), ("plan", {"steps": ["refresh"]})]
    )
    engine, _ = run(tmp_path, model, "a", "Use left.py to create a.py", max_turns=2)
    assert not (tmp_path / "a.py").exists()
    assert engine.swarm_graph.report()["stale"] == 1
    assert "swarm_graph" not in model.packets[1]


def test_recomposition_backtracks_and_rechecks_full_bundle(tmp_path):
    from src.coding.obligations import digest

    g = make_graph(
        tmp_path,
        steps={
            "left": {"outputs": ["a.py"]},
            "right": {"outputs": ["b.py"], "inputs": ["a.py"]},
        },
    )

    def item(name, code):
        value = {name: code}
        return (0, digest(value), value)

    a = item("a.py", "a1")
    b = item("a.py", "a2")
    c = item("b.py", "b")
    pool = {"left": [a, a, b], "right": [c]}
    calls = []

    async def verify(stage, files):
        calls.append(stage)
        ok = stage is not None or files["a.py"] == "a2"
        files.clear()
        return ok

    assert asyncio.run(g.compose(pool, verify, limit=5)) is None
    calls.clear()
    result = asyncio.run(g.compose(pool, verify, limit=6))
    assert result == ({"a.py": "a2", "b.py": "b"}, {"left": b[1], "right": c[1]})
    assert calls == ["left", "right", None] * 2
    assert not g.nodes and not g.ws.passed and not (tmp_path / "a.py").exists()
    pool["left"][0] = (0, "fake", a[2])
    with pytest.raises(ValueError):
        asyncio.run(g.compose(pool, verify))


def test_auto_preview_from_registered_tests_still_requires_full_verification(tmp_path):
    for k in "ab":
        (tmp_path / f"test_{k}.py").write_text(f"from {k} import {k}")
    model = Script(
        [
            write("a", "def a(): return 1"),
            check("a"),
            write("b", "from a import a\ndef b(): return 1"),
            check("b"),
            check("a"),
        ]
    )
    engine, result = run(
        tmp_path,
        model,
        "ab",
        "Create a.py and b.py and check both",
        checks={k: ["python", f"test_{k}.py"] for k in "ab"},
    )
    assert result["status"] == "done"
    assert engine.workspace.previews == [("a", "a.py"), ("b", "b.py")]
    assert model.packets[4]["missing_checks"] == ["a"]
    assert result["checks_passed"] == ["a", "b"]


def test_disputed_output_revokes_dependent_receipts_but_preserves_check(tmp_path):
    seed(tmp_path)
    graph = make_graph(tmp_path)
    for name in ("left", "right", "join", "final"):
        commit(graph, name)
    assert len(graph.valid()) == 4
    ws = graph.ws
    ticket = graph.begin({"name":"left"}, {}, "", 0)
    result = {"ok":True,"output":"same check","swarm_disputed":True}
    graph.end(ticket, result, ws.record(result), 0, disputed=True)
    assert "left" in ws.passed and ws.verified_revision == ws.revision
    assert {node["name"] for node in graph.valid().values()} == {"right"}
    reopened = make_graph(tmp_path, "reopened")
    assert {node["name"] for node in reopened.valid().values()} == {"right"}
