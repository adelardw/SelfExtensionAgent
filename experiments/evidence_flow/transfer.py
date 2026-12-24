"""Offline generalization check. Same starts and evaluation cap, no prompts or model."""

import asyncio
import json
from itertools import combinations
from math import comb
from random import Random

from src.harness.finite_repair import FiniteRepair
from src.harness.recursive import Candidate, Recursive

from .run import HERE, F, read

CAP = 256
SIZES = (8, 12, 16, 24)
TRIALS = 12


def instance(family, n, seed):
    rng = Random(seed)
    if family == "color":
        # A planted proper 3-coloring. The solver receives only oracle scores.
        colors = [rng.randrange(3) for _ in range(n)]
        edges = [
            (i, j)
            for i, j in combinations(range(n), 2)
            if colors[i] != colors[j] and rng.random() < 0.45
        ]
        adjacent = [set() for _ in range(n)]
        for i, j in edges:
            adjacent[i].add(j)
            adjacent[j].add(i)

        def conflicts(x):
            return sum(x[i] == x[j] for i, j in edges)

        def accept(x):
            return all(x[i] not in {x[v] for v in ns} for i, ns in enumerate(adjacent))

        return 3, conflicts, accept
    if family == "packing":
        w = [rng.randint(1, 9) for _ in range(n)]
        cap = max(sum(w[i::3]) for i in range(3))
        rng.shuffle(w)

        def imbalance(x):
            return sum(
                max(0, sum(w[i] for i, b in enumerate(x) if b == j) - cap)
                for j in range(3)
            )

        def fits(x):
            space = [cap] * 3
            for b, weight in zip(x, w, strict=True):
                space[b] -= weight
                if space[b] < 0:
                    return False
            return True

        return 3, imbalance, fits
    if family != "queens":
        raise ValueError(family)

    def collisions(x):
        return sum(
            x[i] == x[j] or abs(x[i] - x[j]) == j - i
            for i, j in combinations(range(n), 2)
        )

    def distinct(x):
        return all(
            len({v + sign * i for i, v in enumerate(x)}) == n for sign in (-1, 0, 1)
        )

    return n, collisions, distinct


async def evaluate():
    data = {}
    for family in ("color", "packing", "queens"):
        cells = []
        for n in SIZES:
            for i in range(TRIALS):
                seed = 11939 + 100 * n + i
                width, conflicts, accept = instance(family, n, seed)
                random = Random(seed + 8)

                def proposal(n=n, width=width, random=random):
                    return tuple(random.randrange(width) for _ in range(n))

                start = proposal()
                domains = (range(width),) * n
                tool = FiniteRepair(
                    domains, conflicts, accept, limit=CAP, seed=seed + 3
                )
                swarm = Recursive(1, width=1, depth=1)
                result = await swarm.solve(
                    Candidate("main", json.dumps(start), False),
                    None,
                    capacity=lambda _: 0,
                    finite=tool,
                )
                if result and (
                    not accept(json.loads(result.source))
                    or conflicts(json.loads(result.source))
                ):
                    raise ValueError("invalid result")
                seen = {start}
                valid = accept(start)
                while not valid and len(seen) < CAP:
                    candidate = proposal()
                    if candidate not in seen:
                        seen.add(candidate)
                        valid = accept(candidate)
                cells.append(
                    {
                        "size": n,
                        "seed": seed,
                        "local": bool(result),
                        "control": valid,
                        "local_probes": tool.attempts,
                        "control_probes": len(seen),
                    }
                )
        wins = sum(x["local"] and not x["control"] for x in cells)
        losses = sum(x["control"] and not x["local"] for x in cells)
        count = wins + losses
        data[family] = {
            "rows": cells,
            "wins": wins,
            "losses": losses,
            "descriptive_sign_p": min(
                1,
                2
                * sum(comb(count, i) for i in range(min(wins, losses) + 1))
                / 2**count,
            ),
            "totals": {
                key: sum(row[key] for row in cells)
                for key in ("local", "control", "local_probes", "control_probes")
            },
        }
    return {
        "results": data,
        "source": F((HERE / "transfer.py").read_text()),
        "limit": CAP,
    }


if __name__ == "__main__":
    data = asyncio.run(evaluate())
    path = HERE / "transfer.json"
    if path.exists() and read(path) != data:
        raise RuntimeError("Result drift")
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    for f, d in data["results"].items():
        print(f, d["totals"], d["wins"], d["losses"])
