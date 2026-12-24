from types import SimpleNamespace

import pytest

from src.harness.branch_archive import Archive
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive
from src.harness.repair_ledger import Ledger, changed_coverage, measurement


def result(*bad):
    return {"ok": not bad, "case_outcomes": {k: k not in bad for k in "abcd"}}


def harness():
    s = SimpleNamespace(
        checks=["unit"],
        repair_ledger=True,
        joint=SimpleNamespace(archive=Archive()),
        record=lambda *a, **k: None,
        contract_checks={},
    )
    f = Feedback(s)
    f.ledger.baseline["unit"] = measurement(result("a", "b", "c"))
    f.allowed = lambda actor: actor != "private"
    return f


@pytest.mark.parametrize(
    "changes",
    [
        {"timed_out": True},
        {"denied": True},
        {"truncated": True},
        {"case_outcomes": {}},
        {"case_outcomes": {"a": 1}},
        {"case_outcomes": {"a": False}},
        {"case_outcomes": {"x": True, "b": True, "c": True, "d": True}},
    ],
)
def test_bad_delivery(changes):
    f = harness()
    item = {**result(), **changes}
    assert changed_coverage(item, f.ledger.baseline["unit"])
    assert not f.screen("main", "proposal", "unit", item)["ok"]


def test_progress_frontier_and_negative_memory():
    f = harness()
    for actor, bad in [
        ("main", "ab"),
        ("child", "a"),
        ("repeat", "a"),
        ("peer", "b"),
        ("private", "c"),
        ("worse", "d"),
    ]:
        f.screen(actor, actor, "unit", result(*bad))
    assert f.owner_verdict("main", "stalled") == "fewer_failures"
    assert f.owner_verdict("worse", "stalled") == "regression"
    assert [f.preferred() for _ in range(4)] == ["child", "peer"] * 2
    assert f.archive.cross(f.ledger, "unit", "child", f.allowed).actor == "peer"
    f.screen("child", "child", "unit", result("b"))
    assert f.preferred() is None
    assert not f.screen("main", "pass", "unit", result())["ok"]


def test_no_fabricated_progress_from_stdout_or_absent_baseline():
    assert not measurement({"ok": True, "output": '{"case_outcomes":{"a":true}}'})
    f = harness()
    f.ledger = Ledger()
    f.screen("main", "first", "unit", result("a"))
    assert f.preferred() is None
    assert not f.archive.parents


def test_role_crossing_never_bypasses_price_or_permissions():
    f = harness()
    a = f.archive
    x, y = Candidate("x", "x", False), Candidate("y", "y", False)
    for node, bad, action in [(x, "a", "independent"), (y, "b", "repair")]:
        f.screen(node.actor, node.source, "unit", result(bad))
        f.search.contract_checks[node.source] = (set(), {"unit"})
        a.pending = action
        a.inherit([node], ["fewer_failures"])
    r = Recursive(4, depth=2, width=2, exchange="auto")
    r.feedback = f
    assert r._contrast(x, y) == {"peer_fixes": 1, "protect": 1}
    issues = {"peer_evidence": {"actor": "y"}}
    values = {"pair": 0.1, "repair": 0.3}
    assert a.graph(values, "x", x, issues, f.ledger, "unit")[-1] == "cross"
    assert values["pair"] > values["repair"]
    limited = {"repair": 0.25}
    a.graph(limited, "x", x, issues, f.ledger, "unit")
    assert set(limited) == {"repair"}
    a.pending = "pair"
    a.inherit([x], ["unknown"])
    assert a.lineages["x"] == "independent"


@pytest.mark.parametrize("witness", [False, True])
@pytest.mark.parametrize("game", [False, True])
def test_real_loop_records_root_gain_and_checks_live(
    tmp_path, monkeypatch, game, witness
):
    import asyncio

    from test_swarm_search import CodingHarness, Script, Workspace

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "calc.py"
    body = "    a = x - 1\n    b = y - 2\n    return a, b"
    path.write_text("def adjust(x, y):\n" + body + "\n")

    def check(code):
        return {
            **result(
                *(
                    k
                    for k in ("a", "b")
                    if k + " = " in code
                    and k + " = " + ("x" if k == "a" else "y") + " -" in code
                )
            ),
            "output": "AssertionError",
        }

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            return check(source)

        async def snapshot_check(self, name, network=False):
            return check(path.read_text())

    seen = []
    packets = []

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            seen.append(messages[0]["content"])
            packets.append(str(messages[1:]))
            self.n += 1
            if "content" in schema.model_fields:
                return schema(
                    content=body.replace("x -", "x +")
                    if self.n == 1
                    else body.replace("y -", "y +")
                )
            return schema.model_validate({"action": "finish", "summary": "ok"})

    cfg = {
        "backend": "openrouter",
        "model": "tiny",
        "action_protocol": "tools",
        "planning": "adaptive",
        "adaptive_tools": True,
        "reproduce_first": True,
        "repair_body": True,
        "checks": {"public": ["public"]},
        "required_checks": ["public"],
        "max_turns": 6,
        "swarm_policy": "recursive",
        "swarm_recovery": True,
        "swarm_search": "adaptive",
        "swarm_exchange": "auto",
        "swarm_coevolution": True,
        "swarm_branch_archive": True,
        "swarm_hypothesis_game": game,
        "swarm_case_witness": witness,
        "public_case_examples": {
            "public": {"a": "assert adjust(3,4)[0]==4", "b": "assert adjust(3,4)[1]==6"}
        },
        "max_delegates": 1,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_nodes": 5,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 5,
            },
        },
    }
    engine = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    run = asyncio.run(
        engine.run("Fix calc.py in function adjust. Check public then finish.")
    )
    ev = run["swarm_search"]
    assert any(e["kind"] == "branch-graph" for e in ev)
    assert any(e["kind"] == "hypothesis-assigned" for e in ev) == game
    assert any(e["kind"] == "hypothesis-result" for e in ev) == game
    assert any("Test this hypothesis" in msg for msg in seen) == game
    assert any("assert adjust" in msg for msg in packets) == witness
    assert not any("assert adjust" in msg for msg in seen)
    assert (
        any(e["kind"] == "case-witness" and e["role"] == "owner" for e in ev) == witness
    )
    assert not any("assert adjust" in str(e) for e in ev)
    assert any(
        e["kind"] == "joint-outcome"
        and e["role"] == "owner"
        and e["outcome"] == "fewer_failures"
        for e in ev
    )
    assert (
        run["status"] == "done"
        and check(path.read_text())["ok"]
        and "public" in engine.workspace.passed
    )
