"""Steering, isolation, budget and observed exchange in checked search."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_cognitive_orchestration import setup
from test_recovery_cost import router
from test_swarm_search import Lab, Script, run

from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.coding.terminal import DeveloperConsole
from src.harness.recursive import Candidate, Job
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


@pytest.mark.parametrize("interrupt", [True, False])
@pytest.mark.parametrize("recursive", [False, True])
def test_addressed_retry_uses_the_same_actor_and_discards_stale_answer(
    tmp_path, recursive, interrupt
):
    control = SessionControl()
    seen = []

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            actor = _active.get()
            if "marker-a" in str(messages):
                seen.append(actor)
                assert "marker-b" in str(messages)
            if actor == "mind-1":
                if not seen:
                    control.post("marker-a", target=actor, interrupt=interrupt)
                    control.post("marker-b", target=actor, interrupt=interrupt)
                    if interrupt:
                        await asyncio.wait_for(asyncio.Event().wait(), 1)
                    return schema(content="pass stale")
                return schema(content="pass updated")
            return await super().__call__(messages, schema, effort)

    model = Model(proposals=["bad"] * 8)
    config = {
        "model": "tiny",
        "bounded_build": True,
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "max_turns": 5,
        "planning": "adaptive",
        "swarm_search": "adaptive",
        "max_delegates": 1,
        "orchestration": {
            "enabled": True,
            "local_slots": 1,
            "max_nodes": 7,
            "max_depth": 2,
            "max_branches": 3,
            "decision": {"max_calls": 0},
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 5,
                "consult_after": 0,
            },
        },
    }
    if recursive:
        config["swarm_policy"] = "recursive"
    engine = CodingHarness(tmp_path, model=model, workspace_factory=Lab, config=config)
    result = asyncio.run(engine.run("Create answer.txt and check it", control=control))
    assert seen == ["mind-1"] and not control.pending and not control.steering_failures
    assert (tmp_path / "answer.txt").read_text() == "pass updated"
    assert "pass stale" not in engine.workspace.tried
    assert result["checks_passed"] == ["unit"]
    assert sum(e["kind"] == "steering-delivered" for e in result["swarm_search"]) == 2
    assert "marker-a" not in json.dumps(result["swarm_search"])


def test_close_returns_receipt_without_eating_global_or_sibling(tmp_path):
    o = setup(tmp_path)

    async def fail(node):
        o.control.post("private", target=node.id, interrupt=False)
        o.control.post("global", target="*", interrupt=False)
        raise ValueError("unavailable")

    rows = asyncio.run(
        o.scheduler.group("main", [Branch(mode="reason", task="test", tools=[])], fail)
    )
    assert rows[0]["status"] == "error"
    assert [r["target"] for r in o.control.pending] == ["*"]
    assert [r["target"] for r in o.control.steering_failures] == ["mind-1"]
    assert "private" not in str(o.control.steering_failures)


def test_invalid_terminal_target_does_not_create_permanent_blocker(tmp_path):
    with patch("src.coding.terminal.PromptSession"):
        console = DeveloperConsole(tmp_path, {})
    console.active = SimpleNamespace(done=lambda: False)
    console.control.supervisor = SimpleNamespace(agents={"mind-2": {"status": "done"}})
    for target in ("unknown", "mind-2"):
        asyncio.run(console.line(f"/steer {target} change"))
    assert not console.control.pending


def test_cold_pair_keeps_hard_limits_and_prefers_precise_single_repair(tmp_path):
    a = Candidate("main", "bad", False, "AssertionError")
    jobs = [Job("repair", {"draft": "a"}, "low", ""), Job("reason", {}, "low", "")]
    for slots, expected in [(5, 2), (1, 1), (0, 0)]:
        policy = router(tmp_path)
        policy.recovery.exchange = "both"
        policy.search.o.scheduler.remaining = slots
        policy.search.o.policy.budget.auxiliary_left = slots
        assert len(policy.choose("main", a, jobs)) == expected
    policy = router(tmp_path)
    policy.recovery.exchange = "both"
    assert (
        len(policy.choose("main", Candidate("main", "bad", False, "TypeError"), jobs))
        == 1
    )


@pytest.mark.parametrize("mode", ["isolated", "horizontal", "vertical", "both"])
def test_real_wave_payloads(tmp_path, mode):
    class Checked(Lab):
        async def preview_candidate(self, name, path, source):
            return {"ok": source == "pass", "output": "AssertionError " + source}

    model = Script(proposals=["first", "second", "pass", "pass", "pass"])
    engine, result = run(
        tmp_path,
        model,
        lab=Checked,
        swarm_policy="recursive",
        swarm_recovery=True,
        swarm_exchange=mode,
    )
    events = result["swarm_search"]
    groups = [e for e in events if e["kind"] == "recursive-group"]
    assert groups[0]["roles"] == ["repair", "reason"]
    assert "draft" not in model.packets[1]
    assert engine.token_budget.aux_calls <= 7
    if mode == "isolated":
        assert len(groups) == 1
        return
    assert result["status"] == "done"
    packet = model.packets[2]
    issues = packet["possible_issues"]
    assert ("peer_evidence" in issues) == (mode in ("horizontal", "both"))
    assert ("parent_evidence" in issues) == (mode in ("vertical", "both"))
    assert (groups[1]["level"] == 2) == (mode in ("vertical", "both"))
    if mode == "both":
        assert issues["peer_evidence"]["actor"] != issues["parent_evidence"]["actor"]
        assert "second" not in str(issues["peer_evidence"])


def test_message_burst_stops_at_retry_limit_without_stale_commit(tmp_path):
    control = SessionControl()

    class Burst(Script):
        deliveries = 0

        async def __call__(self, messages, schema, effort):
            if _active.get() == "mind-1":
                self.deliveries += 1
                control.post("replace", target="mind-1", interrupt=False)
                return schema(content="pass stale")
            return await super().__call__(messages, schema, effort)

    model = Burst()
    with patch("src.coding.control.SessionControl", return_value=control):
        engine, _ = run(tmp_path, model, swarm_policy="recursive")
    assert model.deliveries == 4
    assert len(control.steering_failures) == 4 and not control.pending
    assert "pass stale" not in engine.workspace.tried


def test_replay_is_paired_and_no_hidden_scores_change_the_schedule():
    from experiments.swarm_exchange.replay import OUT, summarize

    for path in (OUT, OUT.with_name("alphabetical.json")):
        data = json.loads(path.read_text())
        rows = data.pop("rows")
        assert summarize(rows) == data and all(r["within"] for r in rows)
        with pytest.raises(ValueError):
            summarize(rows[:-1])
        with pytest.raises(ValueError):
            summarize([dict(rows[0], inputs="different"), *rows[1:]])


def test_controlled_exchange_is_not_better_than_single_with_same_observations():
    from experiments.swarm_exchange.channel_control import run as exercise

    result = asyncio.run(exercise())
    assert result["both"] == result["single_shared"]
    assert result["both"]["correct"] == 25
    assert result["horizontal"]["correct"] == result["vertical"]["correct"] == 5
    assert result["isolated"]["correct"] == 1
