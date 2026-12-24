"""Post-selection ceiling from exhaustively recombining each fixed helper layout."""

import asyncio
import itertools
from collections import Counter

from src.coding.swarm_components import _join, _parse, _references, components
from src.security.integrity import inspect

from .evaluate import ROOT, TASKS, check, drafts, freeze
from .hidden import TESTS


def family(sources):
    modules = [m for i, s in enumerate(sources) if (m := _parse(str(i), s))]
    result = set(filter(None, sources))
    for base in modules:
        names = base.definitions.keys()
        peers = [d for d in modules if d.definitions.keys() == names]
        edges = {k: set() for k in names}
        for d in peers:
            for k, fn in d.definitions.items():
                edges[k].update(names & set(_references(fn)))
        groups = components(edges)
        if len(peers) ** len(groups) > 512:
            raise ValueError("Oversized family")
        for donors in itertools.product(peers, repeat=len(groups)):
            current = base
            for donor, group in zip(donors, groups, strict=True):
                if donor is base:
                    continue
                merged = _join(current, donor, group)
                if not merged:
                    break
                current = _parse("mixed", merged)
            else:
                result.add(current.source)
    return sorted(result)


async def main():
    if inspect()["status"] != "verified" or not (ROOT / "scores.json").exists():
        raise ValueError("Freeze primary results first")
    result = {}
    for case, task in TASKS.items():
        rows = Counter()
        for source in family(drafts(case)):
            n = await check(task, source)
            if n == len(task.tests):
                if await check(task, source, TESTS[case]) == n:
                    rows["accepted"] += 1
                else:
                    rows["public_only"] += 1
            else:
                rows[list(task.tests)[n]] += 1
        print(case, sum(rows.values()), dict(rows), flush=True)
        result[case] = dict(rows)
    freeze(ROOT / "ceiling.json", result)


if __name__ == "__main__":
    asyncio.run(main())
