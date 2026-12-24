"""Finite full-information reference for Robust.lean. No model or task labels."""

from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random

from ..run import ROOT, run


@dataclass(frozen=True)
class Game:
    scores: tuple[int, ...]
    # state -> action -> possible next states, each action takes one round
    transitions: tuple[tuple[tuple[int, ...], ...], ...]

    def solve(self, horizon):
        if horizon < 0 or len(self.scores) != len(self.transitions):
            raise ValueError("invalid game")

        @cache
        def step(n, s):
            score, action = self.scores[s], None
            if n:
                for i, successors in enumerate(self.transitions[s]):
                    if not successors or any(
                        t < 0 or t >= len(self.scores) for t in successors
                    ):
                        raise ValueError("invalid successors")
                    v = min(step(n - 1, t)[0] for t in successors)
                    if v > score:
                        score, action = v, i
            return score, action

        return step(horizon, 0)


def exhaustive(g):
    # Enumerate every deterministic two-round policy (including stopping),
    # and every adverse outcome, without calling the Bellman implementation.
    states = range(len(g.scores))
    best = g.scores[0]
    for next_states in g.transitions[0]:
        for plan in product(*(range(-1, len(g.transitions[t])) for t in states)):
            outcomes = []
            for t in next_states:
                if plan[t] == -1:
                    outcomes.append(g.scores[t])
                else:
                    outcomes.extend(g.scores[k] for k in g.transitions[t][plan[t]])
            best = max(best, min(outcomes))
    return best


def main():
    rng = Random(5197)
    better = 0
    for _ in range(500):
        g = Game(
            tuple(rng.randrange(-3, 6) for _ in range(4)),
            tuple(
                tuple(
                    tuple(rng.randrange(4) for _ in range(rng.randrange(1, 4)))
                    for _ in range(rng.randrange(3))
                )
                for _ in range(4)
            ),
        )
        v, _ = g.solve(2)
        assert v == exhaustive(g)
        _, a = g.solve(1)
        # Replan greedily at the second step, unless the first decision was stop.
        greedy = (
            g.scores[0]
            if a is None
            else min(
                max(
                    [g.scores[t]]
                    + [
                        min(g.scores[k] for k in targets)
                        for targets in g.transitions[t]
                    ]
                )
                for t in g.transitions[0][a]
            )
        )
        assert v >= greedy
        better += int(v > greedy)
    # Choose between immediate partial progress and a fork with an offline
    # fallback. Both outcomes permit a second step, one recovers less value.
    g = Game((0, 3, 0, 0, 7, 5), (((1,), (2, 3)), (), ((4,),), ((5,),), (), ()))
    assert g.solve(1) == (3, 0) and g.solve(2) == (5, 1)
    result = {
        "seed": 5197,
        "games": 500,
        "matched": 500,
        "strict_vs_greedy": better,
        "fallback_example": [list(g.solve(n)) for n in range(3)],
    }
    print(result)
    run.engine.freeze(ROOT / "audit/game.json", result)


if __name__ == "__main__":
    main()
