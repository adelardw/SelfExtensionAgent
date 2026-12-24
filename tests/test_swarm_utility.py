from types import SimpleNamespace

import pytest
from test_swarm_search import Lab, Script, run

from src.coding.swarm_feedback import Offer
from src.coding.swarm_utility import Utility, signature
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_return_on_low_value_and_reserve():
    state = SimpleNamespace(task="x", failed=[], record=lambda *a, **k: None)
    offer = Offer("repair", 999, {"draft": "a" * 12000, "failure": "x"}, "fix")
    u = Utility()
    assert not u.choose(state, [offer], 0, 50000)
    assert not u.choose(state, [offer], 2, 3000)
    assert u.choose(state, [offer], 2, 50000)
    assert not u.choose(state, [offer], 2, 0)


def test_cost_and_same_failure_switch():
    state = SimpleNamespace(task="x", failed=[], record=lambda *a, **k: None)
    offers = [
        Offer("repair", 0, {"failure": "TypeError line 4"}, "fix"),
        Offer("reason", 0, {}, "derive"),
    ]
    u = Utility()
    assert u.choose(state, offers, 4, 20000)[0][0].role == "repair"
    u.tokens["repair"] = 3000
    assert u.choose(state, offers, 4, 20000)[0][0].role == "reason"
    state.failed = [("a", "1", "TypeError line 3"), ("b", "2", "TypeError line 7")]
    assert signature(state.failed[0][2]) == signature(state.failed[1][2])
    assert Utility().choose(state, offers, 4, 20000)[0][0].role == "reason"


def test_observation_changes_next_action(tmp_path):
    model = Script(proposals=["wrong", "pass"])
    engine, res = run(tmp_path, model, swarm_policy="utility")
    assert not engine.config["learn"] and engine.config["model"] == "tiny"
    assert res["checks_passed"] == ["unit"]
    log = res["swarm_search"]
    assert [e["action"] for e in log if e["kind"] == "utility"] == ["repair", "reason"]
    assert [e["gain"] for e in log if e["kind"] == "utility-result"] == [0, 1000]
    assert "draft" not in model.packets[-1]
    assert model.parallel == 1


def test_progress_is_not_success(tmp_path):
    class Evolving(Lab):
        async def preview_candidate(self, name, path, source):
            return {
                "ok": source == "pass",
                "output": "SyntaxError" if source == "wrong" else "AssertionError",
            }

    model = Script(proposals=["valid", "pass"])
    _, res = run(tmp_path, model, lab=Evolving, swarm_policy="utility")
    log = res["swarm_search"]
    assert [e["gain"] for e in log if e["kind"] == "utility-result"] == [600, 1000]
    assert model.packets[1]["draft"] == "valid"
    assert res["checks_passed"] == ["unit"]


def test_clean_uses_no_workers(tmp_path):
    model = Script("pass")
    _, res = run(tmp_path, model, swarm_policy="utility")
    assert res["checks_passed"] == ["unit"] and not model.packets


def test_measured_failure_changes_independent_prompt():
    s = SimpleNamespace(family="prediction", failed=[("a", "code", "accuracy 0.39")])
    offers = [
        Offer("reason", 1, {}, "derive"),
        Offer("repair", 2, {"draft": "a"}, "fix"),
    ]
    revised = Utility().prepare(s, offers)
    assert "nonlinear" in revised[0].instruction and revised[0].context == {}
    assert revised[1] == offers[1]
    s.failed.clear()
    assert Utility().prepare(s, offers) == offers


def test_rewrite_names_are_bounded_and_only_use_relevant_lemmas():
    from src.coding.swarm_utility import rewrites

    decl = "theorem foldEq (x : Nat) : fold x = x\ntheorem other : False\ntheorem junk] : fold = 1"
    assert list(rewrites(decl, "theorem claim (a : Nat) : fold a = a := by")) == [
        "  simp_all [foldEq] <;> omega\n"
    ]
    assert not list(rewrites(decl, "theorem foo : True := by"))


def test_rewrite_handles_goal_marker_in_preamble():
    from src.coding.swarm_utility import rewrites

    goal = "Write the body after := by. The goal is\ntheorem claim (x : Nat) : twice x = x + x := by"
    rules = "theorem foldEq (x : Nat) : twice x = x + x"
    assert list(rewrites(rules, goal)) == ["  simp_all [foldEq] <;> omega\n"]
