"""Offline diagnostic only. Known mutation states must never reach live workers."""

import asyncio
import json
from functools import cache
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from .run import CASES, d, inputs, r


def decision_tree(states, keys, *, return_policy=False):
    """Minimum total queries for equally likely controls, then minimum worst depth.

    Stop at a class of observationally equivalent controls. This is diagnostic
    planning on a known table, never an early acceptance criterion.
    """

    @cache
    def solve(group):
        if all(states[i] == states[group[0]] for i in group):
            return 0, 0, None
        options = []
        for key in keys:
            a = tuple(i for i in group if states[i][key])
            b = tuple(i for i in group if not states[i][key])
            if not a or not b:
                continue
            ac, ad, _ = solve(a)
            bc, bd, _ = solve(b)
            options.append((len(group) + ac + bc, 1 + max(ad, bd), key))
        return min(options)

    start = tuple(range(len(states)))
    tree_cost, depth, _ = solve(start)

    def trace(state):
        group = start
        path = []
        while (key := solve(group)[2]) is not None:
            path.append(key)
            group = tuple(j for j in group if states[j][key] == state[key])
        return group, path

    # Replay every control, including indistinguishable states.
    calls = 0
    for i, state in enumerate(states):
        group, path = trace(state)
        calls += len(path)
        if i not in group or any(states[j] != state for j in group):
            raise ValueError("lost a distinction")
    if calls != tree_cost:
        raise ValueError("inconsistent query accounting")
    return trace if return_policy else (tree_cost, depth)


def separate(states, *, return_keys=False):
    """Minimum public sensor subset preserving all observable pairwise distinctions."""
    ids = sorted(states[0])
    if not ids or not all(set(row) == set(ids) for row in states):
        raise ValueError("unstable suite")
    pairs = list(combinations(range(len(states)), 2))

    def distinguishes(keys):
        return {
            pair
            for pair in pairs
            if any(states[pair[0]][k] != states[pair[1]][k] for k in keys)
        }

    full = distinguishes(ids)
    minimal = next(
        keys
        for n in range(len(ids) + 1)
        for keys in combinations(ids, n)
        if distinguishes(keys) == full
    )
    if return_keys:
        return minimal
    cost, depth = decision_tree(states, ids)
    return {
        "adaptive_calls": cost,
        "max_depth": depth,
        "minimum_fixed_calls": len(minimal) * len(states),
        "all_calls": len(ids) * len(states),
        "states": len(states),
        "pairs": len(pairs),
        "binary": sum(
            all(states[i].values()) != all(states[j].values()) for i, j in pairs
        ),
        "count": sum(
            sum(states[i].values()) != sum(states[j].values()) for i, j in pairs
        ),
        "vector": len(full),
        "min_sensors": len(minimal),
        "public_sensors": len(ids),
        "indistinguishable": [list(p) for p in pairs if p not in full],
    }


async def main():
    report = {}
    with inputs(), d.study(), TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for name, c in CASES.items():
            if c.domain == "lean":
                continue
            _, original, broken, _ = c.parts()
            variants = [
                original,
                *(original.replace(a, b, 1) for a, b in c.mutation),
                broken,
            ]
            if len(variants) != 4 or len(set(variants)) != 4:
                raise ValueError("need four distinct controls")
            states = []
            for body in variants:
                check = await r.repair.grade(c, body, root, False)
                states.append(check["case_outcomes"])
            report[name] = separate(states)
    totals = {
        k: sum(v[k] for v in report.values())
        for k in (
            "pairs",
            "binary",
            "count",
            "vector",
            "min_sensors",
            "public_sensors",
            "adaptive_calls",
            "minimum_fixed_calls",
            "all_calls",
        )
    }
    print(json.dumps({"totals": totals, "by_target": report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
