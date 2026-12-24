"""Checked communication masks never create an evidence channel."""

import asyncio
from itertools import product
from types import SimpleNamespace as NS

import pytest

from src.harness.edge_lattice import CARDS, EdgeLattice, mask
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive, checked_search


def cards(bits):
    return {
        k: {"actor": "donor", "checks_passed": 1}
        for bit, k in CARDS.items()
        if bits & bit
    }


def test_all_capability_intersections_and_no_other_context_change():
    for offered, ceiling, scarce in product(range(4), range(4), (True, False)):
        hints = {**cards(offered), "other": 7}
        d = EdgeLattice(ceiling).select(hints, gain=True, scarce=scarce)
        assert d["allowed"] == offered & ceiling
        assert d["selected"] & ~d["allowed"] == 0
        assert hints == {**cards(d["selected"]), "other": 7}
        assert mask(hints) == d["selected"]


@pytest.mark.parametrize("bad", [-1, True, 4, "0", None])
def test_bad_cap_fails_closed(bad):
    with pytest.raises(ValueError):
        EdgeLattice(bad)


def test_selective_suppression_with_cost_and_local_credits():
    lattice = EdgeLattice()

    def choose():
        return lattice.select(cards(3), gain=True, scarce=False)

    d = choose()
    assert d["selected"] == 3
    assert lattice.observe(d, ["passed", "unknown"]) is None
    assert choose() == d
    assert lattice.observe(d, ["stalled", "regression"]) == -0.5
    next_choice = choose()
    assert next_choice["selected"] == 2
    assert lattice.observe(next_choice, ["fewer_failures"]) > 0
    assert choose()["support"] == 1
    assert lattice.select(cards(2), gain=True, scarce=False)["support"] == 0
    assert EdgeLattice().select(cards(3), gain=True, scarce=False) == d
    big = {"peer_evidence": {"actor": "c" * 140}}
    assert EdgeLattice().select(big.copy(), gain=False, scarce=False)["selected"] == 1
    assert EdgeLattice().select(big.copy(), gain=False, scarce=True)["selected"] == 0


@pytest.mark.parametrize("cap", range(4))
@pytest.mark.parametrize("missing", [False, True])
def test_runtime_credits_only_complete_matching_waves(cap, missing):
    # Simulate the real worker handoff and registered public checks without inference.
    controller = NS(version=lambda *a: 0, is_cancelled=lambda a: False)
    cfg = {"swarm_exchange": "auto", "swarm_edge_lattice": True, "swarm_edge_mask": cap}
    search = NS(
        o=NS(
            config={"max_depth": 2, "max_branches": 2},
            control=controller,
            harness=NS(config=cfg),
        ),
        path="x.txt",
        expected=None,
        proof_block=False,
        failed=[("main", "bad", "failed")],
        passing=[],
        checks=["a", "b"],
        capacity=lambda *args: 3,
        current=lambda: True,
        trace=[],
        contract_checks={"bad": (set(), {"a", "b"})},
        progress={"main": (0, 0)},
    )
    search.record = lambda kind, **kw: search.trace.append(dict(kind=kind, **kw))
    search.evidence = Feedback(search)
    names = iter(["left", "right", "final"])
    packets = []

    async def wave(jobs, parent, profiles):
        rows = []
        for _, _, context in jobs:
            name = next(names)
            hints = context.get("possible_issues", {})
            packets.append((parent, mask(hints)))
            for key in CARDS.values():
                if key in hints and not missing:
                    search.record(
                        "exchange-input",
                        actor=name,
                        source=hints[key]["actor"],
                        edge=key,
                    )
            if not missing:
                search.record("delivery", actor=name)
            rows.append({"id": name, "result": NS(content=name)})
        return rows

    async def evaluate(actor, source):
        if actor == "final":
            search.passing.append(source)
            return
        ok = {"a" if actor == "left" else "b"}
        search.contract_checks[source] = (ok, {"a", "b"} - ok)
        search.failed.append((actor, source, "failed"))
        search.progress[actor] = (1, 0)

    search.wave, search.evaluate = wave, evaluate
    assert asyncio.run(checked_search(search, "bad")) == "final"
    assert packets[:2] == [("main", 0)] * 2
    assert len(packets) == 3 and packets[-1][0] in ("left", "right")
    assert packets[-1][1] == cap
    events = [e for e in search.trace if e["kind"] == "recursive-lattice-result"]
    assert len(events) == 2
    assert [e["reward"] for e in events] == ([None, None] if missing else [0.5, 1.0])


def test_no_private_edge_and_manual_policies_unchanged():
    r = Recursive(4, depth=2, width=2, exchange="auto", lattice=EdgeLattice())
    r.parents["secret"] = "main"
    r.roles["secret"] = "reason"
    r.remember(Candidate("secret", "draft", False, "SyntaxError"))
    r.shareable = lambda _: False
    r.plan("main", Candidate("main", "bad", False, "ValueError"), 2)
    assert r.events[0]["offered"] == 0
    with pytest.raises(ValueError):
        Recursive(1, depth=1, width=1, exchange="isolated", lattice=EdgeLattice())
