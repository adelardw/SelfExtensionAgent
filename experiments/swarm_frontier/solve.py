"""Finite conditional planning on observable states. No API and no model weights."""

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations

State = Hashable


@dataclass(frozen=True)
class Action:
    name: str
    cost: int
    needs: frozenset[str]
    outcomes: Mapping[str, State]


@dataclass(frozen=True)
class Interface:
    start: State
    features: frozenset[str]
    # Answers must already be acceptable in every world in the belief.
    answers: Callable[[State], frozenset[str]]
    menu: Callable[[State], tuple[Action, ...]]


@dataclass(frozen=True)
class Certificate:
    # A winning node covers every observation for one action.
    # A losing node exhibits one bad outcome for each legal action.
    won: bool
    answer: str | None = None
    arcs: tuple[tuple[str, str, "Certificate"], ...] = ()


def legal(game, state, features, budget):
    if not features <= game.features or type(budget) is not int or budget < 0:
        raise ValueError("invalid pool or budget")
    moves = {}
    seen = set()
    for a in game.menu(state):
        if (
            type(a.cost) is not int
            or a.cost <= 0
            or not a.outcomes
            or a.name in seen
            or not a.needs <= game.features
        ):
            raise ValueError("invalid or duplicate transition")
        seen.add(a.name)
        if a.needs <= features and a.cost <= budget:
            moves[a.name] = a
    return moves


def synthesize(game, features, budget):
    @cache
    def visit(s, b):
        moves = legal(game, s, features, b)
        if answers := game.answers(s):
            return Certificate(True, min(answers))
        blocked = []
        for a in moves.values():
            paths = []
            for obs, t in a.outcomes.items():
                child = visit(t, b - a.cost)
                edge = (a.name, obs, child)
                if not child.won:
                    blocked.append(edge)
                    break
                paths.append(edge)
            else:
                return Certificate(True, arcs=tuple(paths))
        return Certificate(False, arcs=tuple(blocked))

    return visit(game.start, budget)


def check(game, features, budget, cert):
    """Check a certificate without invoking the optimizer."""

    def visit(s, b, node):
        moves = legal(game, s, features, b)
        if type(node.won) is not bool:
            return False
        if node.answer is not None:
            return node.won and not node.arcs and node.answer in game.answers(s)
        if node.won:
            if not node.arcs:
                return False
            action = moves.get(node.arcs[0][0])
            if action is None or any(n != action.name for n, _, _ in node.arcs):
                return False
            labels = [o for _, o, _ in node.arcs]
            if len(labels) != len(action.outcomes) or set(labels) != set(
                action.outcomes
            ):
                return False
        else:
            if (
                game.answers(s)
                or len(moves) != len(node.arcs)
                or {n for n, _, _ in node.arcs} != set(moves)
            ):
                return False
        for n, o, child in node.arcs:
            a = moves[n]
            if (
                o not in a.outcomes
                or node.won != child.won
                or not visit(a.outcomes[o], b - a.cost, child)
            ):
                return False
        return True

    return visit(game.start, budget, cert)


def powerset(features):
    ordered = sorted(features)
    for n in range(len(ordered) + 1):
        for subset in combinations(ordered, n):
            yield frozenset(subset)


def frontier(game, budget):
    minimal = []
    for pool in powerset(game.features):
        if any(m <= pool for m in minimal):
            continue
        cert = synthesize(game, pool, budget)
        if not check(game, pool, budget, cert):
            raise ValueError("certificate mismatch")
        if cert.won:
            minimal.append(pool)
    return minimal
