"""Additive tasks. No altered upstream files, seed implementations or replay."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import early, run

TASKS = {
    "starlette": (
        "datastructures.py",
        None,
        "duplicates(query)",
        "Add a utility for diagnosing duplicate query parameters. Given a raw query string without the leading question mark, return a list of the decoded keys that occur more than once, each once, sorted lexicographically. Use Starlette QueryParams semantics, including empty values and percent encoding.",
        None,
        "from starlette._candidate import duplicates as call",
        (("a=1&b=3&a=4",), ("q=one",), ("x&x=&b=2&b=3",)),
        (
            ("",),
            ("n+m=2&n%20m=3",),
            ("%41=x&a&a=B",),
            ("=1&=2",),
            ("x=1&x=1&x=1",),
            ("c&a&b&c&a&b",),
        ),
    ),
    "networkx": (
        "algorithms/components/strongly_connected.py",
        None,
        "cyclic(edges)",
        "Add a utility for a dependency planner. Input is a list of directed edges as pairs of integer IDs. Return a sorted list of the distinct vertices belonging to at least one directed cycle, including self loops. Duplicate edges are legal. NetworkX APIs are available.",
        None,
        "from networkx._candidate import cyclic as call",
        (([[2, 1], [1, 2], [2, 4]],), ([[1, 2], [2, 3]],), ([[3, 4], [4, 2], [2, 3]],)),
        (
            ([],),
            ([[4, 4]],),
            ([[1, 2], [1, 2], [2, 3], [3, 2], [3, 4]],),
            ([[-1, -1], [1, 2], [2, 1], [0, 2]],),
            ([[1, 2], [2, 3], [3, 1], [4, 5], [5, 4]],),
            ([[1, 2], [2, 3], [1, 3]],),
        ),
    ),
}


def reference(case):
    if case == "starlette":
        from collections import Counter
        from urllib.parse import parse_qsl

        def duplicate(text):
            counts = Counter(k for k, _ in parse_qsl(text, keep_blank_values=True))
            return sorted(k for k, v in counts.items() if v > 1)

        return duplicate

    def cyclic(edges):
        reach = {tuple(e) for e in edges}
        for v in sorted({i for e in edges for i in e}):
            reach |= {(a, d) for a, b in reach for c, d in reach if b == v == c}
        return sorted(i for i, j in reach if i == j)

    return cyclic


def generate(case):
    def variations(seed):
        (x,) = seed
        if case == "starlette":
            for y in (x + "&" + x, x + "&k&k=", x + "&a&%61", x.replace("&", "&z&")):
                yield (y,)
        else:
            for y in (x + x[:1], x[::-1], x + [[9, 9]], x[1:]):
                yield (y,)

    return variations


def populate(root, p):
    run.copy_package(root, p.case)
    assert not (root / p.target).exists()


async def preflight():
    for case, t in TASKS.items():
        p = run.project(case)
        inputs = list(run.panel(run.domain(p)))
        assert inputs and all(x not in inputs and x not in t[6] for x in t[7])
        batch = [*inputs, *t[6], *t[7]]
        for x in batch:
            reference(case)(*x)
        source = "def " + t[2] + ": return []"
        answers = await run.observe(p, source, batch)
        assert answers == [[]] * len(batch) and not (await run.grade(p, source))["ok"]


async def main(action):
    root = run.HERE / "extensions"
    original = run.manifest

    def manifest():
        spec = original()
        spec["script_extensions"] = run.fingerprint(Path(__file__).read_text())
        spec["protocol"] = (
            "One 9B and one 30B block per package, additive features only. "
            + spec["protocol"].replace("Two repeats per project/model, ", "")
        )
        return spec

    def jobs():
        for i, k in enumerate(TASKS):
            for m in range(2):
                for a in range(2):
                    yield k, 0, m, ("prior", "search")[(i + m + a) % 2]

    with (
        patch.multiple(
            early,
            ROOT=root,
            TASKS=TASKS,
            reference=reference,
            generate=generate,
            preflight=preflight,
        ),
        patch.multiple(run, populate=populate, manifest=manifest, jobs=jobs),
    ):
        await early.main(action)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
