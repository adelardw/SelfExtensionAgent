"""One model, many roles. All model calls here are scripted."""

import asyncio
from itertools import combinations
from random import Random

import pytest
from test_parallel_minds import setup
from test_swarm_search import Lab, Script, run

from src.coding.decision import Branch
from src.coding.swarm_feedback import Offer, choose, pack, score, size
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_matches_exact_subset_optimizer():
    random = Random(213)
    for _ in range(90):
        offers = [
            Offer(
                "implement",
                random.randrange(18),
                {
                    "target_function": str(random.randrange(3)),
                    "context": "x" * random.randrange(1600),
                },
                str(i),
            )
            for i in range(random.randrange(9))
        ]
        capacity = random.randrange(8)
        budget = random.randrange(1, 24000)

        def utility(selected, budget=budget):
            net = sum(score(a) - 1 - 8000 // budget for a in selected)
            overlap = sum(
                x.context["target_function"] == y.context["target_function"]
                for x, y in combinations(selected, 2)
            )
            return net - 4 * overlap

        picked = choose(offers, capacity, budget)
        value = sum(g for _, g in picked)
        assert value == utility([a for a, _ in picked])
        assert value == max(
            utility(group)
            for k in range(capacity + 1)
            for group in combinations(offers, k)
        )
        assert len(picked) <= capacity and all(g > 0 for _, g in picked)


def test_volume_and_ties():
    offers = [
        Offer("implement", 5, {"target_function": str(i)}, "build")
        for i in range(10000)
    ]
    assert len(choose(offers, 10000, 100000000)) == 10000
    assert len(choose(offers, 2, 100000000)) == 2
    assert not choose(offers, 10000, 2000)
    assert not choose(offers, 0, 100000000)


def test_handoff_is_role_and_budget_specific():
    base = {"task": "цель", "target": "a.py"}
    payload = {
        **base,
        "api": "метод",
        "reference": "非" * 1070,
        "draft": "private",
        "failure": "err",
        "untrusted_examples": ["example"],
    }
    assert pack(payload, "reason", 12) == base
    out = pack(payload, "reason", 50000)
    assert out == {**base, "api": "метод"}
    assert size(out) - size(base) <= 3200
    assert pack(payload, "repair", 50000)["draft"] == "private"
    assert "failure" not in pack(payload, "review", 50000)


def test_identical_assignments_receive_distinct_packets(tmp_path):
    async def scenario():
        scheduler = setup(tmp_path).scheduler
        branch = Branch(mode="implement", context="isolated", task="same", tools=[])

        async def receive(node, packet):
            await asyncio.sleep(0)
            return packet["id"]

        with pytest.raises(ValueError):
            await scheduler.group("main", [branch] * 2, receive, packets=[{}])
        assert scheduler.created == 0
        result = await scheduler.group(
            "main", [branch] * 2, receive, packets=[{"id": 1}, {"id": 2}]
        )
        assert [r["result"] for r in result] == [1, 2]

    asyncio.run(scenario())


def test_clean_solo_and_budget(tmp_path):
    model = Script("pass")
    _, result = run(tmp_path, model, swarm_policy="feedback")
    assert result["checks_passed"] == ["unit"]
    assert not model.packets
    assert any(e.get("reason") == "clean" for e in result["swarm_search"])
    model = Script()
    engine, _ = run(tmp_path / "limited", model, calls=5, swarm_policy="feedback")
    assert not model.packets and not engine.token_budget.aux_calls


def test_plateau_restarts_without_draft(tmp_path):
    model = Script(proposals=["wrong", "pass-again", "wrong"])
    _, result = run(tmp_path, model, swarm_policy="feedback")
    assert result["status"] == "done"
    waves = [r for r in result["swarm_search"] if r.get("action") == "delegate"]
    assert [w["roles"] for w in waves] == [["repair"], ["reason", "implement"]]
    assert waves[1]["reason"] == "plateau" and waves[1]["parent"] == "main"
    assert model.packets[0]["draft"] == "wrong"
    assert all("draft" not in p and "failure" not in p for p in model.packets[1:])


def test_measured_progress_descends_and_verifies(tmp_path):
    class Evolving(Lab):
        async def preview_candidate(self, name, path, source):
            return {
                "ok": source == "pass",
                "output": "SyntaxError" if source == "wrong" else "AssertionError",
            }

    model = Script(proposals=["fixed syntax", "pass"])
    engine, result = run(tmp_path, model, lab=Evolving, swarm_policy="feedback")
    assert result["checks_passed"] == ["unit"]
    assert engine.control.orchestrator.scheduler.nodes["mind-2"].parent == "mind-1"
    assert model.packets[1]["draft"] == "fixed syntax"
    assert all(
        not n.tools
        for k, n in engine.control.orchestrator.scheduler.nodes.items()
        if k != "main"
    )


def test_equal_rank_child_can_get_vertical_repair(tmp_path):
    model = Script(proposals=["another draft", "pass"])
    engine, result = run(tmp_path, model, swarm_policy="feedback")
    assert result["checks_passed"] == ["unit"]
    waves = [e for e in result["swarm_search"] if e.get("action") == "delegate"]
    assert waves[1]["reason"] == "untried-child"
    assert waves[1]["parent"] == "mind-1" and "repair" in waves[1]["roles"]
    assert model.packets[1]["draft"] == "another draft"
    assert engine.token_budget.aux_calls <= 7


@pytest.mark.parametrize("recover", [True, False])
def test_truncation_uses_different_offer_but_fatal_aborts(tmp_path, recover):
    from src.coding.model import OutputBudgetExceeded
    from src.coding.supervisor import _active

    class Fault(Script):
        failed = False

        async def __call__(self, messages, schema, effort):
            if _active.get() != "main" and not self.failed:
                self.failed = True
                if recover:
                    raise OutputBudgetExceeded({})
                raise RuntimeError("unavailable")
            return await super().__call__(messages, schema, effort)

    model = Fault(proposals=["pass", "wrong"])
    _, result = run(tmp_path, model, swarm_policy="feedback")
    if recover:
        assert result["checks_passed"] == ["unit"]
        assert all("draft" not in p for p in model.packets)
    else:
        assert not model.packets
