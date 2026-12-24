import json
from itertools import product
from pathlib import Path

import pytest

from experiments.swarm_structure.archive import audit, read
from experiments.swarm_structure.boundaries import Groups, factor, messages
from experiments.swarm_structure.demo import example, verify, worker
from experiments.swarm_structure.online import Issue, Swarm
from experiments.swarm_structure.probe import challenge, coordinate

NAMES = ("a", "b", "c")
DOMAIN = [(0, 1)] * 3
PARTITIONS = (
    ((0,), (1,), (2,)),
    ((0, 1), (2,)),
    ((0, 2), (1,)),
    ((1, 2), (0,)),
    ((0, 1, 2),),
)


def test_every_ternary_boolean_relation():
    rows = list(product(*DOMAIN))
    for mask in range(256):
        oracle = {x: bool(mask & (1 << i)) for i, x in enumerate(rows)}
        result = factor(NAMES, DOMAIN, oracle)
        if mask == 0:
            assert result is None
            continue
        blocks, _ = result
        accepted = {x for x in rows if oracle[x]}
        for partition in PARTITIONS:
            block = {i: j for j, g in enumerate(partition) for i in g}
            safe = all(
                x in accepted
                or any(
                    not any(all(y[i] == x[i] for i in g) for y in accepted)
                    for g in partition
                )
                for x in rows
            )
            assert safe == all(
                len({block[NAMES.index(k)] for k in g}) == 1 for g in blocks
            )
            witness, _ = challenge(accepted, partition, oracle.get, 1000)
            assert safe == (witness is None)


def test_pure_three_way_dependency():
    fixes = {x: sum(x) % 2 == 0 for x in product(*DOMAIN)}
    blocks, conflicts = factor(NAMES, DOMAIN, fixes)
    assert blocks == (NAMES,)
    assert {e for e, v in conflicts} == {NAMES}
    ok = [x for x in fixes if fixes[x]]
    assert len(set(messages(ok, (0,)).values())) == 2
    assert coordinate(NAMES, ok, fixes.get, 100)[0] == (NAMES,)
    assert coordinate(NAMES, ok, lambda x: None, 100)[1] == []


def test_audit_and_guard():
    with pytest.raises(ValueError):
        factor(NAMES, DOMAIN, {(1, 1, 1): True})
    with pytest.raises(ValueError):
        factor(tuple(range(10000)), [(1,)] * 10000, {})
    result = audit()
    assert json.loads(json.dumps(result)) == read(
        Path(__file__).parents[1] / "experiments/swarm_structure/report.json"
    )


def test_two_overlapping_teams_and_direct_request():
    s = example()
    assert s.solve(verify, worker) == dict.fromkeys(s.state, "1")
    assert s.finished and not s.pending and s.left == 0
    turns = [e[1] for e in s.events if e[0] == "turn"]
    assert [t.mode for t in turns if t.actor == "writer"] == [
        "repair",
        "reason",
        "review",
    ]
    assert s.groups.blocks() == (
        ("format",),
        ("writer", "reader", "index"),
        ("client",),
    )
    assert turns[-1].route == (4,)
    assert set(dict(turns[-1].context)) == {"index", "client"}
    assert len([e for e in s.events if e[0] == "ack"]) == 5


def test_inconclusive_denied_stale_or_no_reserve_cannot_complete():
    s = example()
    assert s.solve(lambda x: None, worker) is None
    s = example()
    s.grants = {}
    assert s.solve(verify, worker) is None and s.left == 15
    s = example()
    live = [True]

    def stale(turn):
        live[0] = False
        return "1"

    assert s.solve(verify, stale, current=lambda: live[0]) is None
    assert s.state["format"] == "0"
    s = Swarm({"a": "0", "b": "0"}, budget=3)
    assert (
        s.solve(lambda x: Issue(("a", "b"), "conflict"), lambda t: pytest.fail())
        is None
    )
    assert s.pending and not s.finished
    s = example()
    s.left -= 1
    assert s.solve(verify, worker) is None and s.pending and not s.finished


def test_many_logical_groups_no_recursion():
    g = Groups(range(20000))
    for i in range(0, 20000, 2):
        g.join((i, i + 1))
    assert len(g.blocks()) == 10000
    for i in range(1, 19999, 2):
        g.join((i, i + 1))
    assert len(g.blocks()) == 1


def test_one_owner_can_act_on_multiple_components_without_spawning():
    s = example()
    solo = Swarm(s.state, owners=dict.fromkeys(s.state, "one"), budget=16)
    assert solo.solve(verify, worker) == dict.fromkeys(s.state, "1")
    turns = [e[1] for e in solo.events if e[0] == "turn"]
    assert {t.team for t in turns} == {("one",)}
    assert len({t.target for t in turns}) == 5


def test_discover_team_from_swaps_without_labelled_scope():
    initial = ("0", "0", "0")
    other = ("0", "1", "1")

    def check(row):
        return row[1] == row[2]

    groups, trace = coordinate(NAMES, [initial, other], check, budget=3)
    assert groups == (("a",), ("b", "c"))
    assert len(trace) == 1
    changed, _, _, _, failed = trace[0]
    scope = tuple(NAMES[i] for i in changed)

    def verifier(row):
        return True if check(tuple(row.values())) else Issue(scope, "failed-swap")

    s = Swarm(dict(zip(NAMES, failed)), budget=4)
    assert s.solve(verifier, lambda turn: "0") == dict(zip(NAMES, initial))
    assert {e[1].team for e in s.events if e[0] == "turn"} == {("b", "c")}
