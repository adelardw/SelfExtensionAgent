from types import SimpleNamespace

import pytest
from test_branch_archive import result
from test_collective_control import setup

from src.harness.edge_lattice import EdgeLattice, peer_value
from src.harness.recursive import Candidate, Recursive


def wave(*donors):
    _, s, root, _, c, router = setup("send")
    r = Recursive(6, depth=3, width=2, exchange="auto", lattice=EdgeLattice())
    r.feedback = s.evidence
    r.remember(root)
    for actor, bad in (("x", "ab"), *donors):
        r.parents[actor] = "main"
        r.roles[actor] = "repair"
        r.level[actor] = 1
        s.contract_checks[actor] = (set(), {"unit"})
        s.evidence.screen(actor, actor, "unit", result(*bad))
        r.remember(Candidate(actor, actor, False, "wrong result"))
    return r, s, r.history[1], c, router


def test_peer_price_penalizes_conflicts_and_bytes():
    card = {"actor": "p", "peer_fixes": 1, "protect": 0}
    assert peer_value(card, 2) > peer_value({**card, "protect": 1}, 2)
    assert peer_value(card, 2) > peer_value(card, 2, scarce=True)
    assert peer_value({**card, "actor": "a" * 600}, 2) < 0


def test_peer_market_scores_compatible_public_evidence():
    r, s, x, *_ = wave(
        ("private", "a"), ("regression", "d"), ("same", "ab"), ("p", "bc"), ("q", "c")
    )
    s.joint.witnesses = True
    s.o = SimpleNamespace(
        ws=SimpleNamespace(public_case_examples={"unit": {"a": "assert foo(1)==2"}})
    )
    offers = r._market(x)
    assert len(offers) == 2
    assert max(offers)[1] == {
        "actor": "q",
        "peer_fixes": 2,
        "protect": 1,
        "fix": "foo(1)==2",
    }
    r.parents["q"] = "x"
    assert [card["actor"] for _, card in r._market(x)] == ["p"]
    r.shareable = lambda a: a != "p"
    assert r._market(x) == []


@pytest.mark.parametrize("reason", ["incomplete", "unstable", "ceiling", "hidden"])
def test_no_misleading_offers(reason):
    r, s, x, *_ = wave(("peer", "c"))
    if reason == "incomplete":
        s.evidence.incomplete.add("peer")
    elif reason == "unstable":
        s.evidence.ledger.unstable.add("unit")
    elif reason == "ceiling":
        r.lattice = EdgeLattice(2)
    else:
        r.shareable = lambda a: a != "x"
    assert r._market(x) == []


@pytest.mark.parametrize(
    "addressed,wrong", [(False, False), (True, True), (True, False)]
)
def test_end_to_end_addressed_dispatch_and_source_matching(addressed, wrong):
    r, s, x, c, router = wave(("p", "c"))
    batch = {"pair": r.plan("x", x, 2)}
    # Hold the offered card constant to isolate the effect of addressing.
    c.addressed = addressed
    choices = c.plan(router, "logic", "x", x, batch, {"pair": 1.0}, {})
    jobs = c.dispatch(choices["pair"], batch["pair"])
    assert len(jobs) == 2
    rows = []
    for job in jobs:
        actor = job.role
        hints = job.context["possible_issues"]
        assert ("peer_evidence" in hints) == (actor == "repair" or not addressed)
        assert hints["parent_evidence"]["actor"] == "x"
        s.record("delivery", actor=actor)
        for field in ("peer_evidence", "parent_evidence"):
            if field in hints:
                source = (
                    "other"
                    if wrong and field == "peer_evidence"
                    else hints[field]["actor"]
                )
                s.record("exchange-input", actor=actor, edge=field, source=source)
        s.evidence.screen(actor, actor, "unit", result())
        rows.append(Candidate(actor, actor, True))
    c.finish(rows, s.evidence, 100)
    assert (s.trace[-1]["kind"] == "graph-censored") == wrong
    assert c.received["logic", "repair"] == int(addressed and not wrong)
    assert not c.received["logic", "reason"]
    if addressed:
        c.received["logic", "repair"] += 8
        assert jobs[c.recipient(jobs, "logic")].role == "reason"


def test_market_can_change_archive_parent_but_not_when_channel_disabled():
    r, s, x, _, _ = wave(("p", "c"))
    assert r._parent(r.history).actor == "p"
    s.joint.witnesses = True
    s.o = SimpleNamespace(
        ws=SimpleNamespace(public_case_examples={"unit": {"a": "assert foo(1)==2"}})
    )
    # p has one residual. x has two and can borrow both from p, while
    # the reverse direction risks two regressions and fixes only one.
    assert r._parent(r.history) == x
    r.lattice = EdgeLattice(2)
    assert r._parent(r.history).actor == "p"


def test_last_slot_preserves_a_public_example_without_metadata():
    r, s, anchor, *_ = wave(("p", "c"))
    r.left = 1
    s.joint.witnesses = True
    sample = "from foo import foo\nassert foo({'x':set(),'y':{'x'}}) == {'x':{'y'},'y':set()}"
    s.o = SimpleNamespace(
        ws=SimpleNamespace(public_case_examples={"unit": {"a": sample}})
    )
    _, card = r._market(anchor)[0]
    assert "foo(" in card["fix"]
    assert "from" not in card["fix"]


def test_only_narrow_public_imports_are_compacted():
    from src.harness.peer_examples import public_line

    assert public_line("from f import f\nassert f(1) == 1") == "assert f(1) == 1"
    for row in (
        "x\nassert f()",
        "from f import g\nassert g()",
        "from f import f\nassert f()\nmore",
        "from f import f\nassert g()",
    ):
        assert public_line(row) is None
