"""Regression cases for evidence, dependency closure and scoped negative recall."""

import json

import pytest
from test_swarm_graph import Lab, Script, check, commit, make_graph, run, seed, write

from src.coding.swarm_graph import MAX_FAILURES, MAX_FILES, SwarmGraph
from src.runtime import hitl


def test_removed_descendants_revoke_same_revision_passes(tmp_path):
    seed(tmp_path)
    graph = make_graph(tmp_path)
    for name in ("left", "right", "join", "final"):
        commit(graph, name)
    commit(graph, "left", ok=False, exit_code=1)
    assert graph.ws.passed == {"right", "join", "final"}
    assert set(graph.lost_checks()) == {"join", "final"}
    assert [n["name"] for n in graph.valid().values()] == ["right"]
    assert graph.ready() == ["left"]
    assert graph.packet("task")["failed"][0]["check"] == "left"
    assert graph.target("joined.py") is None
    commit(graph, "left")
    assert set(graph.lost_checks()) == {"join", "final"}
    assert graph.ready() == ["join"]
    assert not graph.failures


@pytest.mark.parametrize("declared", [False, True])
def test_unchecked_package_dependencies_are_tracked_even_inside_tests(
    tmp_path, declared
):
    seed(tmp_path)
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("from . import adapter")
    (package / "adapter.py").write_text("from .core import compute")
    (package / "core.py").write_text("import pkg.adapter\ndef compute(): return 42")
    (tmp_path / "tests.py").write_text("import pkg")
    g = make_graph(
        tmp_path, steps={"left": {"outputs": ["left.py"]}} if declared else {}
    )
    g.ws.changed.add("left.py")
    g.ws.checks["left"] = ["python", "tests.py"]
    g = SwarmGraph(g.ws, {"swarm_steps": g.plan}, set(g.ws.checks))
    commit(g, "left")
    packet = g.packet("Check left.py")
    assert packet["checked"]
    assert set(g.nodes[0]["files"]) >= {
        "pkg/__init__.py",
        "pkg/adapter.py",
        "pkg/core.py",
    }
    (package / "core.py").write_text("def compute(): return 13")
    assert not g.current(packet)
    assert g.lost_checks() == ["left"]


def test_dependency_limit_abstains_instead_of_trusting_partial_scope(tmp_path):
    for i in range(MAX_FILES + 1):
        (tmp_path / f"part{i}.py").write_text(f"import part{i + 1}")
    graph = make_graph(tmp_path, steps={})
    graph.ws.changed.add("part0.py")
    assert graph.begin({"name": "left"}, {}, "", 0) is None


@pytest.mark.parametrize(
    "change", ["command", "receipt", "input", "dependency", "output", "spec"]
)
def test_negative_recall_requires_matching_evidence_and_dependency_receipts(
    tmp_path, change
):
    seed(tmp_path)
    graph = make_graph(tmp_path)
    commit(graph, "left")
    commit(graph, "right")
    eid = commit(
        graph, "join", ok=False, exit_code=1, output="AssertionError: private payload"
    )
    other = make_graph(tmp_path, "next")
    packet = other.packet("joined.py")
    assert packet["failed"][0]["failure"] == "counterexample"
    assert "private payload" not in other.path.read_text() + json.dumps(packet)
    assert other.current(packet) and not other.ws.passed
    assert {node["name"] for node in other.valid().values()} == {"left", "right"}
    assert other.ready() == ["join"]
    if change == "command":
        other.ws.checks["join"].append("--strict")
    elif change == "receipt":
        (graph.ws.directory / f"{eid}.json").write_text("{}")
    elif change == "dependency":
        commit(other, "left", ok=False, exit_code=1)
        assert not any(row["name"] == "join" for row in other.failures)
    elif change == "input":
        (tmp_path / "data.csv").write_text("new input")
    elif change == "output":
        (tmp_path / "joined.py").write_text("new output")
    else:
        other.plan["join"]["inputs"] = ["left.py"]
    assert not other.current(packet)
    assert "join" not in [
        r["check"] for r in other.packet("joined.py").get("failed", [])
    ]


@pytest.mark.parametrize(
    "cause",
    [
        "denied",
        "timed_out",
        "truncated",
        "disputed",
        "unrecorded",
        "interrupted",
        "network",
    ],
)
def test_no_negative_credit_for_inconclusive_results(tmp_path, cause):
    seed(tmp_path)
    graph = make_graph(tmp_path)
    ticket = graph.begin({"name": "left", "network": cause == "network"}, {}, "", 0)
    result = {
        "ok": False,
        "exit_code": -1 if cause == "interrupted" else 1,
        cause: True,
    }
    eid = graph.ws.record({} if cause == "unrecorded" else result)
    graph.end(ticket, result, eid, 0, disputed=cause == "disputed")
    assert not graph.failures
    assert "failed" not in graph.packet("left.py")


def test_failure_replaced_by_verification_only_success(tmp_path):
    graph = make_graph(tmp_path, steps={})
    (tmp_path / "answer.py").write_text("import math")
    graph.ws.changed.add("answer.py")
    commit(graph, "left", ok=False, exit_code=1)
    assert not graph.packet("Different task other.py")
    assert not graph.packet("Inspect answer.py", limit=32)
    other = make_graph(tmp_path, "next", steps={})
    packet = other.packet("Inspect answer.py")
    assert "failed" in packet and "checked" not in packet
    ticket = other.begin({"name": "left"}, {}, "Check answer.py", 0)
    other.ws.passed.add("left")
    other.ws.verified_revision = other.ws.revision
    result = {"ok": True}
    other.end(ticket, result, other.ws.record(result), 0)
    assert not other.current(packet) and len(other.valid()) == 1
    assert not make_graph(tmp_path, "last", steps={}).failures


@pytest.mark.parametrize("ok", [True, False])
def test_new_local_import_invalidates_existing_receipt(tmp_path, ok):
    graph = make_graph(tmp_path, steps={})
    (tmp_path / "answer.py").write_text("import external")
    graph.ws.changed.add("answer.py")
    commit(graph, "left", ok=ok, exit_code=int(not ok))
    packet = graph.packet("Check answer.py")
    assert packet
    (tmp_path / "external.py").write_text("pass")
    assert not graph.current(packet)


def test_session_and_negative_retention_are_bounded(tmp_path):
    graph = make_graph(tmp_path, steps={}, mode="session")
    for i in range(MAX_FAILURES + 2):
        name = f"part{i}.py"
        (tmp_path / name).write_text("pass")
        graph.ws.changed = {name}
        commit(graph, "left", ok=False, exit_code=1)
    assert len(graph.failures) == MAX_FAILURES
    assert not graph.packet("part0.py")
    assert not make_graph(tmp_path, steps={}, mode="session").failures
    assert not make_graph(tmp_path, steps={}).failures
    assert make_graph(tmp_path, steps={}, mode="session", resume=True).packet(
        "part2.py"
    )["failed"]


def test_parent_uses_failure_then_recovers_with_fresh_check(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    original = Lab.snapshot_check

    async def with_code(self, name, network=False):
        result = await original(self, name, network)
        return {**result, "exit_code": int(not result["ok"])}

    monkeypatch.setattr(Lab, "snapshot_check", with_code)
    model = Script(
        [
            write("a", "def a(): return 0"),
            check("a"),
            ("read", {"path": "a.py"}),
            ("edit", {"path": "a.py", "old": "return 0", "new": "return 1"}),
            check("a"),
        ]
    )
    _, result = run(
        tmp_path,
        model,
        "a",
        "Create a.py and run check a",
        swarm_steps={"a": {"outputs": ["a.py"]}},
    )
    assert any(p.get("swarm_graph", {}).get("failed") for p in model.packets)
    assert result["checks_passed"] == ["a"]
    assert result["swarm_graph"]["failures"] == 0
