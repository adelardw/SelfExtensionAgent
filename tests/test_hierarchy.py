import json
from types import SimpleNamespace as NS

import pytest
from test_swarm_graph import Script, check, run, write

from src.harness.collective_policy import Graph, variants
from src.harness.hierarchy import Hierarchy, integration, merge
from src.harness.recovery import fingerprint
from src.runtime import hitl


def test_full_message_lattice():
    for upper in range(4):
        assert variants(
            Graph("repair", upper), [Graph("pair", 3)], ("repair", "pair"), upper
        ) == {
            Graph(action, m)
            for action in ("repair", "pair")
            for m in range(4)
            if m & upper == m
        }


def test_event_merge():
    a, b = map(fingerprint, ["a", "b"])
    e = {
        "stage": a,
        "assembly": b,
        "id": fingerprint([a, b]),
        "problem": a,
        "action": "repair",
        "edges": 1,
        "genes": "0101111",
    }
    assert merge([e], [e]) == [e]
    for change in (
        {"edges": 2},
        {"genes": "invalid"},
        {"id": b},
        {"extra": "text"},
    ):
        with pytest.raises(ValueError):
            merge([e], [dict(e, **change)])


def test_disjoint_green_modules_are_not_a_joint_pass():
    live = {k: {"id": k, "needs": []} for k in "abc"}
    assert not integration(live, set(live))
    live["c"]["needs"] = ["a", "b"]
    assert integration(live, set(live)) == "c"


@pytest.mark.parametrize(
    "mode,gate", [("local", False), ("shared", False), ("shared", True)]
)
def test_checked_module_graph(tmp_path, monkeypatch, mode, gate):
    from test_swarm_graph import Lab

    original = Lab.snapshot_check

    async def verify(ws, name, network=False):
        if name == "join":
            return {
                "ok": all([(await original(ws, k))["ok"] for k in "ab"]),
                "output": "integration",
            }
        return await original(ws, name, network)

    monkeypatch.setattr(Lab, "snapshot_check", verify)
    names = ["a", "b"] + ["join"] * int(gate)
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    plan = {"a": {"outputs": ["a.py"]}, "b": {"outputs": ["b.py"], "inputs": ["a.py"]}}
    model = Script(
        [
            write("a", "def a(): return 0"),
            check("a"),
            write("b", "from a import a\ndef b(): return 0"),
            check("b"),
            check("a"),
        ]
        + [check("join")] * int(gate),
        ["def a(): return 1\ndef b(): return 1"] * 12,
    )
    engine, r = run(
        tmp_path,
        model,
        names,
        "Create a.py and b.py and check both",
        swarm_policy="recursive",
        swarm_steps=plan,
        swarm_continual="project",
        swarm_collective="send",
        swarm_hierarchy=mode,
        bounded_build=True,
    )
    trace = r["swarm_search"]
    stages = [e for e in trace if e["kind"] == "hierarchy-stage"]
    assert [s["check"] for s in stages] == ["a", "b"], trace
    assert r["status"] == "done", trace
    assert sum(e["kind"] == "selection" for e in trace) == 2
    assert stages[1]["hints"] == int(mode == "shared"), trace
    assert engine.workspace.passed == set(names)
    files = list(tmp_path.rglob("hierarchy-*.json"))
    assert bool(files) == gate, [e for e in trace if "hierarchy" in e["kind"]]
    if mode == "shared" and not gate:
        assert any(e["kind"] == "hierarchy-quarantine" for e in trace)
    if files:
        assert len(json.loads(files[0].read_text())) == 2


def test_no_stale_hints_or_unchecked_memory():
    g = NS(
        mode="session",
        plan={"one": {}},
        checks={},
        damaged=False,
        observed={"one": (2, "e")},
    )
    control = NS(version=lambda: 0, pending=False)
    s = NS(o=NS(control=control), continual=NS(profile=NS(key="m")))
    h = Hierarchy(s, g, "shared")
    h.proposals["one"] = ("a.py", "sha", 1, "1100110", "repair", 1, "z")
    row = {"id": "e", "name": "one", "files": {"a.py": "sha"}, "needs": []}
    assert h.receipts({"e": row})
    assert not h.receipts({"e": dict(row, needs=["stale"])})
    assert not h.receipts({"e": dict(row, files={"a.py": "new"})})
    assert not h.receipts({})


def test_stage_envelope(tmp_path):
    from src.coding.budget import TokenBudget

    b = TokenBudget(96000)
    b.protect(None, calls=16, main=4, tokens=0, usd=0)
    graph = NS(
        plan={k: {"outputs": [k]} for k in "abc"},
        checks=dict.fromkeys("abc"),
        mode="session",
        ws=NS(path=lambda k: tmp_path / k),
    )
    owner = NS(policy=NS(budget=b), scheduler=NS(remaining=10))
    h = Hierarchy(
        NS(o=owner, record=lambda *a, **kw: None, continual=NS(profile=NS(key="m"))),
        graph,
        "shared",
    )
    for i, stage in enumerate("abc"):
        b.main_calls = 1 + 2 * i
        b.aux_calls = 2 * i
        h.reserve(stage)
        assert b.call_floor == 10
        assert h.worker_limit == 2 * i + 2
        (tmp_path / stage).touch()
    b.call_floor = 15
    h.reserve("c")
    assert b.call_floor == 15 and b.auxiliary_left == 0


def test_recall_requires_live_independent_coverage(tmp_path):
    from src.coding.obligations import digest

    checks = {"a": ["a"], "b": ["b"], "audit": ["all"]}
    ids = {k: fingerprint(k) for k in checks}
    plan = {k: {"outputs": [k + ".py"]} for k in "ab"}
    outputs = {"a.py": "sha-a", "b.py": "sha-b"}
    nodes = {
        ids[k]: {
            "name": k,
            "needs": [],
            "command": digest(checks[k]),
            "files": dict(outputs) if k == "audit" else {k + ".py": outputs[k + ".py"]},
        }
        for k in checks
    }
    graph = NS(
        mode="project",
        plan=plan,
        checks={k: digest(v) for k, v in checks.items()},
        path=tmp_path / "graph.json",
        valid=lambda: nodes,
        target=lambda path: "b",
        observed={},
        damaged=False,
        ws=NS(checks=checks),
    )
    s = NS(
        o=NS(
            control=NS(version=lambda: 0, pending=False),
            policy=NS(budget=NS(call_limit=0)),
        ),
        continual=NS(profile=NS(key="m"), path=True),
        record=lambda *a, **kw: None,
        disputed=lambda p, h: False,
    )
    hint = {
        "stage": ids["a"],
        "assembly": ids["audit"],
        "id": fingerprint([ids["a"], ids["audit"]]),
        "genes": "1010101",
        "edges": 0,
        "problem": fingerprint("logic"),
        "action": "repair",
    }
    Hierarchy(s, graph, "shared").store.write_text(json.dumps([hint]))
    h = Hierarchy(s, graph, "shared")
    assert h.begin("b.py", {"b"}) and h.hints == [hint]
    nodes[ids["a"]]["files"]["a.py"] = "changed"
    assert h.begin("b.py", {"b"}) and not h.hints
    nodes[ids["a"]]["files"]["a.py"] = "sha-a"
    nodes.pop(ids["audit"])
    assert h.begin("b.py", {"b"}) and not h.hints
