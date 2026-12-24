import asyncio
from types import SimpleNamespace

import pytest
from test_swarm_search import Lab, Script, run

from src.coding.harness import CodingHarness
from src.coding.swarm_feedback import size
from src.coding.swarm_space import configure, packet_for, proof_neighbors, turn
from src.coding.tool_scope import scope_packet
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_one_model_preserves_caps():
    o = {
        "max_nodes": 5,
        "decision": {"backend": "jev", "max_calls": 3},
        "critic": {"enabled": True},
    }
    cfg = configure({"orchestration": o, "max_total_tokens": 100, "model": "custom"})
    assert (
        cfg["orchestration"]["same_model"]
        and not cfg["orchestration"]["decision"]["max_calls"]
    )
    assert cfg["model"] == "custom" and cfg["max_total_tokens"] == 100
    assert cfg["orchestration"]["max_nodes"] == 5 and o["critic"]["enabled"]
    assert not cfg["learn"] and cfg["navigation"]["backend"] == "lexical"


def test_reclaim_context_and_reopen():
    c = SimpleNamespace(metrics={})
    config = {"swarm_policy": "space"}
    for packet, expected, target in [
        ({"phase": "verify"}, "check", 4000),
        ({"verified": True}, "close", 2000),
        (
            {"active_failure": {"status": "observed_failure", "output": "ImportError"}},
            "bind",
            8000,
        ),
    ]:
        assert turn(config, packet, c).name == expected and c.target == target
    assert turn({}, {}, c) is None


def test_discovery_only_reduces_the_menu_and_can_restore():
    ws = SimpleNamespace(checks={}, allow_web=True)
    node = SimpleNamespace(
        tools={"web", "context", "read", "math"}, override=False, id="main"
    )
    cfg = configure({"swarm_policy": "space"})
    packet = {"verified": True}
    assert scope_packet(ws, node, ["software", "research"], cfg, packet) == {
        "context",
        "read",
    }
    assert packet["tool_discovery"]["hidden_groups"]["research"] == ["web"]
    ws.tool_focus = ["all"]
    assert scope_packet(ws, node, ["software", "research"], cfg, packet) == node.tools


def test_atomic_evidence_selection():
    s = SimpleNamespace(family="general")
    fields = {
        "task": "frobnicate",
        "target": "target.py",
        "draft": "private",
        "failure": "bad",
        "api": "ø" * 165,
        "excerpts": "frobnicate",
        "untrusted_examples": "private",
    }
    isolated = packet_for(s, "reason", fields, 1050)
    assert isolated == {
        "task": "frobnicate",
        "target": "target.py",
        "excerpts": "frobnicate",
    }
    assert (
        size(isolated) - size({"task": fields["task"], "target": fields["target"]})
        <= 350
    )
    assert packet_for(s, "repair", fields, 0) == {
        k: fields[k] for k in ("task", "target", "draft", "failure")
    }


def test_routing_changes_prompts_and_isolates_retries(tmp_path):
    class Fault(Lab):
        async def preview_candidate(self, name, path, source):
            return {"ok": source == "pass", "output": "SyntaxError"}

    model = Script(proposals=["wrong", "pass", "other"])
    engine, res = run(tmp_path, model, swarm_policy="space", lab=Fault)
    assert res["status"] == "done"
    variants = [r for r in res["swarm_search"] if r["kind"] == "variant"]
    assert len({r["instruction"] for r in variants}) >= 2
    assert any("draft" in p for p in model.packets)
    assert any("draft" not in p for p in model.packets)
    assert all(
        not n.tools
        for k, n in engine.control.orchestrator.scheduler.nodes.items()
        if k != "main"
    )
    assert engine.context_metrics["main"]["routes"]


def test_no_worker_on_clean_or_unfunded(tmp_path):
    for i, source in enumerate(["pass", "wrong"]):
        model = Script(source)
        run(tmp_path / str(i), model, swarm_policy="space", calls=5 if i else 12)
        assert not model.packets


def test_local_candidate_is_checked_before_adoption(tmp_path):
    class Body(Lab):
        async def preview_candidate(self, name, path, source):
            return {"ok": source == "  trivial\n", "output": "no goals to be solved"}

    script = Script("  trivial\n  rfl\n")
    cfg = configure(
        {
            "swarm_policy": "space",
            "checks": {"unit": ["unit"]},
            "required_checks": ["unit"],
            "planning": "adaptive",
            "bounded_build": True,
            "max_turns": 1,
            "orchestration": {
                "enabled": True,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 9,
                    "integration_calls": 4,
                },
            },
        }
    )
    engine = CodingHarness(tmp_path, model=script, config=cfg, workspace_factory=Body)
    result = asyncio.run(
        engine.run(
            "Create answer.txt containing just the tactic body for Lean theorem goal : True := by"
        )
    )
    assert not script.packets and not engine.workspace.passed
    assert (tmp_path / "answer.txt").read_text() == "  trivial\n"
    assert any(
        e.get("actor") == "local-proof-1" and e["ok"] for e in result["swarm_search"]
    )
    assert not list(proof_neighbors("  trivial", "error: No goals to be solved"))
