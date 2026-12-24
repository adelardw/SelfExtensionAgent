from dataclasses import replace

import pytest

from src.harness.memory import Interface, Memory, Recall
from src.harness.recovery import Journal, TransientFailure
from src.harness.swarm import Issue, Swarm

SPEC = Memory(
    "public-v1",
    {
        "lib": Interface("lib"),
        "f": Interface("round-v1", ("lib",), ("exact", "signed")),
    },
    available=frozenset({"good", "bad"}),
)


def new(tmp_path, run, *, spec=SPEC, dep="original", budget=3, **kw):
    return Swarm(
        {"f": "blank", "lib": dep},
        budget=budget,
        contract=run,
        run_id=run,
        family="math",
        journal=Journal(tmp_path / "db"),
        memory=spec,
        **kw,
    )


def verify(x):
    if x["f"] == "good":
        return True
    return Issue(
        ("f",), "round", ("lib",), "round(-1) == -1" if x["f"] == "bad" else ""
    )


def test_failed_episode_survives_and_suppresses_duplicate(tmp_path):
    a = new(tmp_path, "a")
    assert a.solve(verify, lambda t: "bad") is None
    b = new(tmp_path, "b", budget=7)
    observed = []

    def propose(t):
        observed.append(t.memory)
        return "bad" if len(observed) == 1 else "good"

    assert b.solve(verify, propose)
    assert observed[0].avoid == ("round(-1) == -1",)
    assert ("rejected", 1, "f") in b.events
    assert b.state["f"] == "good"
    c = new(tmp_path, "c")
    hint = c.experience.recall("f", c.state, 1)
    assert hint.facts == ("exact", "signed") and hint.team_size == 1
    assert hint.episode == ("reason", "review") and hint.artifact == "good"
    assert new(tmp_path, "b", budget=7).solve(None, None) == b.state
    assert len(new(tmp_path, "d").experience.rows) == 2


def test_new_failure_vetoes_earlier_pass(tmp_path):
    s = new(tmp_path, "s")
    assert s.solve(lambda x: True if x["f"] == "bad" else verify(x), lambda t: "bad")
    a = new(tmp_path, "a")
    assert a.experience.recall("f", a.state, 1).artifact == "bad"
    assert a.solve(verify, lambda t: "bad") is None
    b = new(tmp_path, "b")
    assert not b.experience.recall("f", b.state, 1).artifact
    assert b.experience.veto("f", b.state, "bad")
    assert not b.experience.veto("f", b.state, "good")


def test_isolation_and_relevance(tmp_path):
    assert not new(tmp_path, "a").solve(verify, lambda t: "bad")
    for i, changes in enumerate(
        [
            {"dep": "other"},
            {"epoch": 2},
            {"grants": {"f": {"f", "lib"}}},
            {"spec": replace(SPEC, verifier="new")},
            {"spec": replace(SPEC, negative=False)},
            {
                "spec": replace(
                    SPEC, interfaces={**SPEC.interfaces, "f": Interface("v2")}
                )
            },
        ]
    ):
        s = new(tmp_path, str(i), **changes)
        assert s.experience.recall("f", s.state, 1) == Recall()
        assert not s.experience.veto("f", s.state, "bad")
    with pytest.raises(ValueError, match="contract mismatch"):
        new(tmp_path, "a", spec=replace(SPEC, negative=False))


def test_unattributed_failure_or_timeout_has_no_credit(tmp_path):
    def down(_):
        raise TransientFailure

    for i, check in enumerate(
        [lambda x: None, down, lambda x: Issue(("f", "lib"), "ambiguous")]
    ):
        assert not new(tmp_path, str(i), budget=4).solve(check, lambda t: "bad")
    assert new(tmp_path, "end").experience.rows == []


def test_procedure_requires_support_and_compatible_width(tmp_path):
    for i in ("1", "2"):
        s = new(tmp_path, i)
        assert s.solve(verify, lambda t: "good")
    s = new(tmp_path, "3")
    assert s.experience.recall("f", s.state, 1).procedure == "repair"
    assert s.experience.recall("f", s.state, 2).procedure == ""
    assert s.experience.recall("lib", s.state, 1) == Recall()


def test_memory_recomputed_when_review_sees_new_dependency(tmp_path):
    new(tmp_path, "p").solve(verify, lambda t: "bad")
    s = new(tmp_path, "q", budget=9)

    def joint(x):
        return True if x["lib"] == "updated" else Issue(("lib", "f"), "joint")

    def propose(t):
        if t.target == "lib":
            return "updated" if t.mode != "repair" else None
        if t.mode == "review":
            assert not t.memory.avoid
        else:
            assert t.memory.avoid
        return None

    assert s.solve(joint, propose)
    assert any(e[0] == "turn" and e[1].mode == "review" for e in s.events)


def test_joint_counterexample_does_not_blame_members(tmp_path):
    spec = replace(SPEC, interfaces={"lib": Interface("lib"), "f": Interface("f")})

    def joint(x):
        if x == {"lib": "a", "f": "b"}:
            return Issue(("lib", "f"), "pair", (), "a and b incompatible")
        return Issue(("lib", "f"), "pair")

    def pair(t):
        return "a" if t.target == "lib" else "b"

    s = new(tmp_path, "first", spec=spec, budget=4)
    s.solve(joint, pair)
    second = new(tmp_path, "second", spec=spec, budget=4)
    assert not second.experience.veto("lib", second.state, "a")
    second.solve(joint, pair)
    assert any(e[0] == "rejected_group" for e in second.events)
    assert all(e[1].memory.avoid for e in second.events if e[0] == "turn")
    s = new(tmp_path, "single", spec=spec)
    assert s.experience.recall("lib", s.state, 1) == Recall()
