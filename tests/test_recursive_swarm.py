import asyncio

import pytest

from src.harness.recursive import Candidate, Recursive, credit


def test_nested_and_return():
    s = Recursive(5, depth=3, width=2)
    calls = []

    async def dispatch(parent, jobs):
        out = []
        for j in jobs:
            k = str(len(calls) + 1)
            calls.append((parent, j))
            out.append(Candidate(k, k, k == "5", f"failed {k}"))
        return out

    answer = asyncio.run(
        s.solve(
            Candidate("main", "root", False, "failed 0"), dispatch, capacity=lambda _: 5
        )
    )
    assert answer.actor == "5" and s.left == 0
    assert [p for p, _ in calls] == ["main", "main", "1", "1", "main"]
    assert calls[1][1].context == {}
    assert calls[2][1].context["possible_issues"]["other_failure"] == "failed 2"
    assert s.events[-1]["level"] == 1
    assert any(e["kind"] == "return" for e in s.events)


@pytest.mark.parametrize("cancel", [True, False])
def test_cancel_and_repeat(cancel):
    s = Recursive(4, depth=1, width=2)
    active = True

    async def dispatch(parent, jobs):
        nonlocal active
        active = not cancel
        return [Candidate(str((s.left, i)), "same", cancel) for i in range(len(jobs))]

    assert (
        asyncio.run(
            s.solve(
                Candidate("main", "same", False),
                dispatch,
                capacity=lambda _: 2,
                current=lambda: active,
            )
        )
        is None
    )
    if not cancel:
        assert sum(e["kind"] == "repeat" for e in s.events) == 4 and s.left == 0


def test_local_join():
    s = Recursive(2, depth=1, width=1, python=True)

    async def dispatch(parent, jobs):
        return [Candidate("a", "def f(): return 0\ndef g(): return 2", False, "f")]

    async def compose(text):
        return Candidate("join", text, "return 1" in text and "return 2" in text)

    answer = asyncio.run(
        s.solve(
            Candidate("main", "def f(): return 1\ndef g(): return 0", False, "g"),
            dispatch,
            capacity=lambda _: 1,
            compose=compose,
        )
    )
    assert answer.actor == "join"
    assert s.events[-1]["twice_credit"] == [1, 1]
    assert sum(credit(3, 4, 5, 8)) == 10


def test_budget_and_format():
    with pytest.raises(ValueError):
        Recursive(0, depth=1, width=1)
    s = Recursive(3, depth=1, width=2)
    root = Candidate("main", "bad", False, "SyntaxError")

    async def dispatch(parent, jobs):
        assert len(jobs) == 1 and jobs[0].role == "repair"
        return [Candidate("a", "good", True)]

    assert asyncio.run(s.solve(root, dispatch, capacity=lambda _: 3)).passed
    assert s.left == 2


def test_application(tmp_path, monkeypatch):
    from test_swarm_search import Script, run

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    model = Script(proposals=("bad1", "bad2", "pass", "bad3", "bad4"))
    engine, r = run(tmp_path, model, swarm_policy="recursive")
    assert r["checks_passed"] == ["unit"] and r["status"] == "done"
    assert (tmp_path / "answer.txt").read_text() == "pass"
    groups = [e for e in r["swarm_search"] if e["kind"] == "recursive-group"]
    assert [g["level"] for g in groups] == [1, 2]
    assert groups[-1]["peer"] and model.parallel == 2
    assert not engine.config["learn"] and engine.config["orchestration"]["same_model"]


def test_signature_search_is_bounded_and_sanitized():
    from src.harness.lemma_search import plans

    goal = "theorem target (x : Nat) (h : Q x) : P x := by"
    text = "theorem transfer (x : Nat) (h : Q x) : P x\nlemma injected; eval x"
    assert list(plans(goal, text)) == ["  apply transfer <;> solve_by_elim\n"]
    assert not list(plans(goal, text * 250))
    assert not list(plans(goal, "theorem unsafe; eval x"))


def test_bridge_in_application(tmp_path, monkeypatch):
    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    from test_swarm_search import CodingHarness, Lab, Script

    class Preview(Lab):
        async def preview_candidate(self, name, path, source):
            return {"ok": "apply transfer" in source, "output": "failed"}

    (tmp_path / "Library.lean").write_text(
        "theorem transfer (x : Nat) (h : Q x) : P x := by\n  done\n"
    )
    model = Script()
    config = {
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "max_turns": 1,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "planning": "adaptive",
        "bounded_build": True,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "allocation": {
                "enabled": True,
                "max_model_calls": 10,
                "integration_calls": 4,
            },
        },
    }
    engine = CodingHarness(
        tmp_path, model=model, config=config, workspace_factory=Preview
    )
    result = asyncio.run(
        engine.run(
            "Create answer.txt containing just the tactic body for Lean using Library.lean. "
            "theorem target (x : Nat) (h : Q x) : P x := by"
        )
    )
    assert not model.packets
    assert any(e.get("strategy") == "bridge" for e in result["swarm_search"])
    assert "apply transfer" in (tmp_path / "answer.txt").read_text()


def test_budget_tree_and_reserve_over_many_shapes():
    async def simulate(budget, depth, width):
        graph = Recursive(budget, depth=depth, width=width)
        issued = 0

        async def submit(parent, jobs):
            nonlocal issued
            assert 0 < len(jobs) <= width
            assert graph.level[parent] < depth
            assert graph.left + issued + len(jobs) == budget
            if graph.left == 0:
                assert parent == "main" and len(jobs) == 1
            batch = []
            for _ in jobs:
                issued += 1
                batch.append(
                    Candidate(
                        str(issued),
                        f"candidate {issued}",
                        False,
                        f"defect {issued % 3}",
                    )
                )
            return batch

        result = await graph.solve(
            Candidate("main", "initial", False, "defect 0"),
            submit,
            capacity=lambda _: width,
        )
        assert not result and issued == budget
        assert max(graph.level.values()) <= depth
        return graph

    async def matrix():
        for budget in (1, 2, 3, 5, 6, 9, 17):
            for depth in (1, 2, 4):
                for width in (1, 2, 5):
                    await simulate(budget, depth, width)
        graph = await simulate(64, 5, 8)
        groups = [e for e in graph.events if e["kind"] == "group"]
        assert max(len(e["roles"]) for e in groups if e["level"] > 1) >= 5
        assert len({e["parent"] for e in groups}) > 5

    asyncio.run(matrix())
