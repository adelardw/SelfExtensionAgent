import asyncio
from types import SimpleNamespace as NS

import pytest

from src.coding.swarm_search import SwarmSearch
from src.harness.edge_lattice import EdgeLattice
from src.harness.evidence_flow import (
    exception_laws,
    offer,
    owner_targets,
    select_parent,
)
from src.harness.failure_feedback import Feedback
from src.harness.probes import probe
from src.harness.recursive import Candidate, Recursive
from src.harness.verification import Verification

TASK = """Create metrics/f.py as an importable module. Reference: metrics/g.py. Only the new file may change.
def f(x) returns a number
f([]) must raise ValueError.
"""


def test_ambiguous_reference_stays_a_batch():
    raw = ["metrics/f.py", "metrics/g.py"]
    assert owner_targets(TASK, raw) == raw[:1]
    assert owner_targets(TASK.replace("Reference:", "Edit"), raw) == raw
    assert owner_targets(TASK.replace("Only", "Not only"), raw) == raw
    assert owner_targets(TASK, raw + ["metrics/h.py"]) == raw + ["metrics/h.py"]
    owner = NS(harness=NS(config={"swarm_policy": "recursive", "swarm_recovery": True}))
    search = SwarmSearch(owner, "adaptive")
    search.bind_contract(TASK, {"suite"})
    assert not search.batch_targets and search.contract[0] == raw[0]
    owner.harness.config["swarm_contract_scope"] = False
    search.bind_contract(TASK, {"suite"})
    assert not search.contract and len(search.batch_targets) == 2


@pytest.mark.parametrize(
    "bad",
    [
        'f(open("x")) must raise ValueError.',
        "g([]) must raise ValueError.",
        "f([]) must raise BaseException.",
        "f([]) must raise ValueError unless permitted.",
        "f([]) raises ValueError.\nf([]) raises KeyError.",
        "f(bad=[]) raises TypeError.",
        "f([]) raises ValueError.\ndef f(x) is ambiguous",
    ],
)
def test_abstain_on_unsafe_or_ambiguous_examples(bad):
    assert not exception_laws("def f(x)\n" + bad)


def test_wrong_exception_fails_again_on_final_inspection():
    laws = exception_laws(TASK)
    assert len(laws) == 1
    bad = asyncio.run(probe("def f(x): return x[0]", laws))
    good = asyncio.run(
        probe("def f(x):\n if not x: raise ValueError\n return x[0]", laws)
    )
    assert bad.failed == good.passed == {laws[0].label}
    gate = Verification(obligations=set(bad.failed))
    assert gate.missing(None) and not gate.missing(good)
    assert "ValueError" in bad.witnesses[0]


def test_cycle_counterexample_does_not_depend_on_the_name():
    task = "def order(H) takes a networkx.DiGraph. Raise ValueError on cycles."
    panel = exception_laws(task)
    assert len(panel) == 1 and not exception_laws(task.replace("Raise", "Do not raise"))
    assert not exception_laws(task.replace("(H)", "(H, w)"))
    bad = "import networkx as nx\ndef order(H): return list(nx.topological_sort(H))"
    good = "import networkx as nx\ndef order(H):\n if not nx.is_directed_acyclic_graph(H): raise ValueError\n return list(nx.topological_sort(H))"
    assert asyncio.run(probe(bad, panel)).failed
    assert asyncio.run(probe(good, panel)).passed


def graph():
    r = Recursive(
        6, depth=3, width=2, exchange="auto", lattice=EdgeLattice(), evidence_flow=True
    )
    s = NS(checks=["a", "b", "c"], contract_checks={}, trace=[], repair_ledger=True)
    r.feedback = Feedback(s)

    def row(actor, parent, failed):
        c = Candidate(
            actor, "private-" + actor, False, "private symptom", 3 - len(failed)
        )
        if parent:
            r.parents[actor] = parent
            r.level[actor] = r.level[parent] + 1
            r.roles[actor] = "repair"
        s.contract_checks[c.source] = (set(s.checks) - set(failed), set(failed))
        r.remember(c)
        return c

    row("main", None, "abc")
    a = row("A", "main", "bc")
    row("B", "main", "ac")
    row("A1", "A", "bc")
    b = row("B1", "B", "a")
    return r, a, b


def test_cross_group_beats_sibling_without_sharing_source():
    r, a, b = graph()
    found = select_parent(r, [a])
    assert found.donor == b and found.card == {
        "actor": "B1",
        "peer_passes": [1, 2],
        "preserve": [0],
    }
    jobs = r.plan("A", a, 2)
    assert len(jobs) == 1 and jobs[0].role == "repair"
    card = jobs[0].context["possible_issues"]["peer_evidence"]
    assert card == found.card and "private" not in str(card)
    assert r.level[b.actor] == r.level[a.actor] + 1 and r.parents[b.actor] != a.actor
    r.delivered.add(("A", frozenset({1, 2}), frozenset({0})))
    assert offer(r, a, "A").donor.actor == "B"
    r.lattice.ceiling = 2
    assert not offer(r, a, "A")


@pytest.mark.parametrize(
    "reason", ["private", "missing", "unstable", "incomplete", "overlap"]
)
def test_refuse_unusable_donor(reason):
    r, a, b = graph()
    if reason == "private":
        r.shareable = lambda x: x != "B1"
    if reason == "missing":
        del r.feedback.search.contract_checks[b.source]
    if reason == "incomplete":
        r.feedback.incomplete.add(b.source)
    if reason == "unstable":
        r.feedback.ledger.unstable.add("a")
    if reason == "overlap":
        r.feedback.search.contract_checks[b.source][1].add("c")
    bid = offer(r, a, "A")
    assert not bid or bid.donor.actor == "B"


def test_repeated_generation_never_uses_unpaid_slot():
    r, _, _ = graph()
    r.history = [r.history[0]]
    jobs = r.plan("main", r.history[0], 3)
    assert len(jobs) == 2 and next(j for j in jobs if j.role == "reason").context == {}
    r.left = 2
    assert len(r.plan("main", r.history[0], 3)) == 1
    assert not r.plan("main", r.history[0], 0)


def test_private_recipe_can_remove_all_peer_indices():
    r, a, _ = graph()
    r.packet_focus = True
    (job,) = r.plan("A", a, 2)
    assert job.context["possible_issues"]["failed_public_indices"] == [1, 2]
    assert "[1, 2]" not in job.instruction


def test_dynamic_cross_group_return():
    r = Recursive(
        6, depth=3, width=2, exchange="auto", lattice=EdgeLattice(), evidence_flow=True
    )
    s = NS(checks=list("abcd"), contract_checks={}, trace=[])
    r.feedback = Feedback(s)

    def draft(name, missing):
        s.contract_checks[name] = (set(s.checks) - set(missing), set(missing))
        return Candidate(name, name, not missing, missing, 4 - len(missing))

    calls = []

    async def dispatch(parent, jobs):
        calls.append(parent)
        if len(calls) == 1:
            assert len(jobs) == 2
            return [draft("A", "bcd"), draft("B", "acd")]
        assert len(jobs) == 1
        card = jobs[0].context["possible_issues"]["peer_evidence"]
        if len(calls) == 2:
            assert parent == "A" and card["actor"] == "B"
            actor, missing = "A1", "b"
        else:
            assert parent == "B" and card["actor"] == "A1"
            actor, missing = "B1", ""
        s.trace.extend(
            [
                {"kind": "delivery", "actor": actor},
                {
                    "kind": "exchange-input",
                    "edge": "peer_evidence",
                    "source": card["actor"],
                    "actor": actor,
                },
            ]
        )
        return [draft(actor, missing)]

    verdict = asyncio.run(
        r.solve(draft("main", "abcd"), dispatch, capacity=lambda _: 2)
    )
    assert verdict.actor == "B1" and r.level["B1"] == r.level["A1"] == 2
    assert len(r.delivered) == 2 and r.left == 2


def test_finite_adapter_rejects_bad_conflict_oracle_and_caps_probes():
    from src.harness.finite_repair import FiniteRepair

    adapter = FiniteRepair((range(4),) * 5, lambda x: 0, lambda x: False, limit=9)
    assert (
        adapter.search(["null", "[true]", '{"foo":"bad"}'], current=lambda: True)
        is None
    )
    assert adapter.attempts == adapter.validations == 9
    assert adapter.search([], current=lambda: True) is None
    assert adapter.attempts == 9
    with pytest.raises(ValueError):
        FiniteRepair((range(200),), lambda x: 0, lambda x: True, limit=9)


def test_finite_adapter_uses_one_budget_and_checks_cancellation():
    from src.harness.finite_repair import FiniteRepair

    adapter = FiniteRepair(
        (range(2),) * 2, lambda x: int(x != (0, 1)), lambda x: x == (0, 1), limit=4
    )
    r = Recursive(1, depth=2, width=2)
    result = asyncio.run(
        r.solve(
            Candidate("main", "[1,0]", False),
            None,
            capacity=lambda _: 0,
            finite=adapter,
        )
    )
    assert (
        result.passed and result.actor == "local-repair" and result.source == "[0, 1]"
    )
    assert r.left == 1 and adapter.attempts <= 4
    active = [True]

    def cancel(x):
        active.clear()
        return True

    adapter = FiniteRepair((range(2),), lambda x: 0, cancel, limit=5)
    assert adapter.search(["[0]"], current=lambda: bool(active)) is None
    assert adapter.attempts == 1
