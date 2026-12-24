"""Count distinct genome evaluations in the actual heuristic prefix, then match random search."""

import json
import random
from itertools import product
from unittest.mock import patch

from src.harness import evolution_runtime as evo


def run():
    full = evo.SPACE
    total = 0
    ga_hits = 0
    spent = 0
    random_hits = 0
    random_reps = 32
    rng = random.Random(631)
    for choices in product(((1, 0), (0, 1), (1, 1)), repeat=4):
        rows = [
            {"context": i, "a": a, "b": b}
            for i, (a, b) in enumerate(choices)
            for _ in range(3)
        ]
        train = evo.panel([r for i, r in enumerate(rows) if i % 3 != 2])
        scores = {
            g: evo.score(train, g)[1]
            for g in full
            if g == evo.DEFAULT or evo.improves(train, g, evo.DEFAULT)
        }
        best = max(scores.values())
        seen = set()
        prefixes = []
        original = evo.score

        def observe(table, g, seen=seen, original=original):
            seen.add(g)
            return original(table, g)

        # The third iteration is the final exhaustive audit after two generations.
        class Trace(tuple):
            def __iter__(self, prefixes=prefixes, seen=seen):
                prefixes.append(set(seen))
                return super().__iter__()

        with (
            patch.object(evo, "SPACE", Trace(full)),
            patch.object(evo, "score", observe),
        ):
            _, _, gap = evo.evolve(rows)
        assert len(prefixes) == 3
        tested = prefixes[-1]
        assert gap == best - max(scores[g] for g in tested if g in scores)
        ga_hits += int(gap == 0)
        spent += len(tested)
        rest = [g for g in full if g != evo.DEFAULT]
        for _ in range(random_reps):
            group = [evo.DEFAULT, *rng.sample(rest, len(tested) - 1)]
            random_hits += int(max(scores[g] for g in group if g in scores) == best)
        total += 1
    return {
        "panels": total,
        "heuristic_optima": ga_hits,
        "total_distinct_evaluations": spent,
        "random_optima": random_hits,
        "random_trials": random_reps * total,
        "exhaustive_evaluations": total * len(full),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
