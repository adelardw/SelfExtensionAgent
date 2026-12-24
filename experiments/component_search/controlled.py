"""Deterministic complete factorial test of costed verification. No code execution."""

import asyncio
import itertools
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.obligations import digest
from src.coding.swarm_compose import compose_stages
from src.coding.swarm_graph import SwarmGraph

from .evaluate import ROOT, freeze

NAMES = "abcd"
VECTORS = list(itertools.product((0, 1), repeat=4))
LIMITS = (18, 24, 36, 208)
LAYOUTS = {
    "independent": ("", "", "", ""),
    "chain": ("", "a", "b", "c"),
    "diamond": ("", "a", "a", "bc"),
    "conditional": ("", "a", "b", "ac"),
}
STEPS = {
    k: {"outputs": [k + ".py"], "needs": list(NAMES[:i])} for i, k in enumerate(NAMES)
}
POLICIES = ("prefix", "memo", "adaptive")


def dependencies(layout, i, bit):
    return "" if layout == "conditional" and not bit else LAYOUTS[layout][i]


def options(layout):
    pool = defaultdict(list)
    for i, k in enumerate(NAMES):
        for v in (0, 1):
            code = f"VERSION={v}\n" + "".join(
                f"import {d}\n" for d in dependencies(layout, i, v)
            )
            value = {k + ".py": code}
            pool[k].append((0, digest(value), value))
    return dict(pool)


def cone(layout, label, bits):
    if label is None:
        return bits
    todo = [label]
    used = {}
    while todo:
        key = todo.pop()
        if key not in used:
            used[key] = bits[key]
            todo.extend(dependencies(layout, NAMES.index(key), bits[key]))
    return used


class Cap(Exception):
    pass


async def run(graph, pool, layout, goal, prices, limit, method):
    seen = set()
    spent = 0
    answers = {}

    async def verify(label, files):
        nonlocal spent
        bits = {k[0]: int(s.splitlines()[0].split("=")[1]) for k, s in files.items()}
        local = cone(layout, label, bits)
        key = label, tuple(sorted(local.items()))
        if method == "adaptive":
            assert key not in seen and bits == local
        if method == "memo" and key in answers:
            return answers[key]
        if spent + prices[label] > limit:
            raise Cap
        seen.add(key)
        spent += prices[label]
        if label is None:
            ok = bits == goal
        else:
            ok = goal is None or sum(v - goal[k] for k, v in local.items()) % 2 == 0
        answers[key] = ok
        return ok

    if method == "adaptive":
        stats = {}
        winner = await graph.compose(
            pool, verify, limit=limit, costs=prices, report=stats
        )
        assert stats["spent"] == spent
    else:
        try:
            winner = await compose_stages(STEPS, pool, verify, limit=256)
        except Cap:
            winner = None
    assert spent <= limit
    if winner:
        assert goal is not None and winner[0] == {
            k + ".py": pool[k][v][2][k + ".py"] for k, v in goal.items()
        }
    return (int(bool(winner)), spent)


async def study(graph):
    records = []
    for layout in LAYOUTS:
        pool = options(layout)
        for target in [*VECTORS, None]:
            goal = None if target is None else dict(zip(NAMES, target, strict=True))
            for rotation in range(4):
                prices = {k: 1 + (i + rotation) % 4 for i, k in enumerate(NAMES)} | {
                    None: 3
                }
                for limit in LIMITS:
                    results = {
                        p: await run(graph, pool, layout, goal, prices, limit, p)
                        for p in POLICIES
                    }
                    if limit == max(LIMITS):
                        assert all(
                            ok == int(target is not None) for ok, _ in results.values()
                        )
                        if target is None:
                            unique = {
                                k: {
                                    tuple(
                                        sorted(
                                            cone(
                                                layout,
                                                k,
                                                dict(zip(NAMES, x, strict=True)),
                                            ).items()
                                        )
                                    )
                                    for x in VECTORS
                                }
                                for k in NAMES
                            }
                            bound = 16 * prices[None] + sum(
                                len(u) * prices[k] for k, u in unique.items()
                            )
                            assert bound == results["adaptive"][1] == results["memo"][1]
                    records.append(
                        {
                            "layout": layout,
                            "target": target,
                            "rotation": rotation,
                            "limit": limit,
                            "results": results,
                        }
                    )
    return records


def summarize(records):
    rows = []
    for layout in [*LAYOUTS, "pooled"]:
        for limit in LIMITS:
            for solvable in (True, False):
                cases = [
                    r["results"]
                    for r in records
                    if r["limit"] == limit
                    and (layout == "pooled" or r["layout"] == layout)
                    and (r["target"] is not None) == solvable
                ]
                x = {
                    "layout": layout,
                    "n": len(cases),
                    "limit": limit,
                    "solvable": solvable,
                }
                for p in POLICIES:
                    x[p] = {
                        "solved": sum(c[p][0] for c in cases),
                        "spent": sum(c[p][1] for c in cases),
                        "wins_vs_adaptive": sum(
                            c[p][0] > c["adaptive"][0] for c in cases
                        ),
                        "losses_vs_adaptive": sum(
                            c[p][0] < c["adaptive"][0] for c in cases
                        ),
                    }
                rows.append(x)
                if layout == "pooled" or limit == 24 and solvable:
                    print(
                        layout,
                        limit,
                        solvable,
                        *[
                            (
                                x[p]["solved"],
                                x[p]["spent"],
                                x[p]["wins_vs_adaptive"],
                                x[p]["losses_vs_adaptive"],
                            )
                            for p in POLICIES
                        ],
                    )
    return rows


async def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ws = Workspace(
            root, root / ".sea/coding/simulation", {k: ["oracle"] for k in NAMES}
        )
        try:
            records = await study(SwarmGraph(ws, {}, set(NAMES)))
        finally:
            ws._scratch.cleanup()
    freeze(ROOT / "controlled.json", summarize(records))


if __name__ == "__main__":
    asyncio.run(main())
