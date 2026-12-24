import json
from dataclasses import replace
from itertools import product

import pytest

from .demo import HERE, migration, report
from .solve import Action, Certificate, Interface, check, frontier, powerset, synthesize


def test_freeze_and_thresholds():
    data = json.loads((HERE / "results.json").read_text())
    assert json.loads(json.dumps(report())) == data
    cases = data["frontiers"]
    assert cases["default"]["3"] == []
    assert cases["default"]["4"] == [["delegate", "peer"]]
    assert cases["default"]["5"] == [["delegate", "peer"], ["delegate", "relay"]]
    assert cases["default"]["6"] == [[]]
    assert cases["cheaper_root"]["4"] == [[]]
    assert cases["costly_peer"]["5"] == [["delegate", "relay"]]
    assert cases["one_outage"]["6"] == [["delegate", "peer", "recover"]]


def execute(plan, world, fault):
    # Independent concrete register machine. No use of the planner's belief transition.
    directory, x, y = world
    private = published = delivered = None
    team = broken = False
    while plan.answer is None:
        action = plan.arcs[0][0]
        observation = "ok"
        if action == "create-pair":
            team = True
        elif action == "private-scan":
            assert team
            private = directory
        elif action == "publish-directory":
            assert team and private is not None
            published = private
            observation = str(published)
        elif action == "direct-message":
            assert team and private is not None
            delivered = private
        elif action == "via-owner":
            assert team and published is not None
            delivered = published
        elif action == "root-directory":
            published = directory
            observation = str(directory)
        elif action.startswith("root-read-"):
            observation = str((x, y)[int(action[-1])])
        elif action == "return-codec":
            assert team and delivered is not None and not broken
            if fault:
                observation = "timeout"
                broken, fault = True, False
            else:
                observation = str((x, y)[delivered])
        elif action == "restore-worker":
            assert broken
            broken = False
        else:
            raise AssertionError(action)
        plan = next(child for _, obs, child in plan.arcs if obs == observation)
    assert plan.answer == str((x, y)[directory])


@pytest.mark.parametrize(
    ("remote", "message", "outage"),
    [(3, 1, False), (2, 1, False), (3, 3, False), (4, 1, True)],
)
def test_exact_costs_and_concrete_execution(remote, message, outage):
    g = migration(remote=remote, message=message, outage=outage)
    for budget in range(9):
        mins = frontier(g, budget)
        for pool in powerset(g.features):
            p = synthesize(g, pool, budget)
            assert check(g, pool, budget, p)
            # Independent path-cost oracle for these four parameter settings.
            costs = [2 * remote]
            if "delegate" in pool:
                # Ask a worker for the directory, then let the root read the selected shard.
                costs.append(3 + remote)
            if not outage or "recover" in pool:
                if {"delegate", "peer"} <= pool:
                    costs.append(3 + message + 2 * int(outage))
                if {"delegate", "relay"} <= pool:
                    costs.append(5 + 2 * int(outage))
            assert p.won == (min(costs) <= budget) == any(m <= pool for m in mins)
            if p.won:
                for world in product((0, 1), repeat=3):
                    execute(p, world, False)
                    if outage:
                        execute(p, world, True)


def test_refuse_incomplete_certificates():
    g = migration()
    p = synthesize(g, g.features, 4)
    while len(p.arcs) == 1:
        p = p.arcs[0][2]
    assert len(p.arcs) == 2
    assert not check(g, g.features, 4, Certificate(True, answer="0"))
    original = synthesize(g, g.features, 4)

    def drop_one(node):
        if len(node.arcs) == 2:
            return replace(node, arcs=node.arcs[:1])
        a, o, child = node.arcs[0]
        return replace(node, arcs=((a, o, drop_one(child)),))

    assert not check(g, g.features, 4, drop_one(original))
    assert not check(g, g.features, 3, original)
    failed = synthesize(g, g.features, 3)
    assert failed.arcs
    assert not check(g, g.features, 3, replace(failed, arcs=failed.arcs[:-1]))


def test_same_observation_cannot_branch_on_private_state():
    game = migration()
    pair = next(a for a in game.menu(game.start) if a.name == "create-pair").outcomes[
        "ok"
    ]
    scan = next(a for a in game.menu(pair) if a.name == "private-scan").outcomes
    assert set(scan) == {"ok"} and scan["ok"].worlds == game.start.worlds
    assert not game.answers(scan["ok"])


@pytest.mark.parametrize(
    ("cost", "outcomes"), [(1, {}), (0, {"ok": 1}), (-1, {"ok": 1})]
)
def test_no_free_cycles_or_empty_outcomes(cost, outcomes):
    g = Interface(
        0,
        frozenset(),
        lambda s: frozenset(),
        lambda s: (Action("x", cost, frozenset(), outcomes),),
    )
    with pytest.raises(ValueError):
        synthesize(g, g.features, 3)


def test_positive_cost_cycle_and_common_answer():
    g = Interface(
        0,
        frozenset(),
        lambda s: frozenset(),
        lambda s: (Action("retry", 1, frozenset(), {"again": s}),),
    )
    losing = synthesize(g, g.features, 6)
    assert not losing.won and check(g, g.features, 6, losing)
    common = replace(g, answers=lambda s: frozenset({"shared"}))
    assert synthesize(common, g.features, 0).answer == "shared"


def test_after_partial_delegation_owner_can_finish():
    game = migration(remote=4, outage=True)
    pool = frozenset({"delegate"})
    p = synthesize(game, pool, 7)
    assert p.won and not synthesize(game, pool, 6).won
    for bit in (0, 1):
        node = p
        for action, label in [
            ("create-pair", "ok"),
            ("private-scan", "ok"),
            ("publish-directory", str(bit)),
        ]:
            node = next(c for a, o, c in node.arcs if a == action and o == label)
        assert {a for a, _, _ in node.arcs} == {f"root-read-{bit}"}
    for world in product((0, 1), repeat=3):
        execute(p, world, True)
