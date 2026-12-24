"""Unmodified installed implementations, exact mathematical target, no seeded implementation."""

import asyncio
import json
import sys
from fractions import Fraction
from types import SimpleNamespace as NS

import numpy

from src.coding.control import SessionControl
from src.coding.swarm_search import SwarmSearch
from src.harness.discovery import Discovery, Domain, python_observe, variations
from src.runtime import hitl


def exact(xs):
    return float(sum(map(Fraction, xs)) / len(xs))


def nonempty(args):
    for (xs,) in variations(args):
        if xs:
            yield (xs,)


async def main():
    hitl.set_work_mode("auto")
    control = SessionControl()
    control.execution = "auto"
    seeds = (([1e16, -1e16, 1.0],), ([1.0, 2.0, 3.0],))
    spec = Domain("average.py", "average", seeds, exact, generate=nonempty)
    owner = NS(
        control=control,
        ws=NS(experiment_domains={"mean": spec}),
        harness=NS(config={}),
        supervisor=NS(event=lambda *args, **kw: None),
    )
    search = SwarmSearch(owner, "adaptive")
    search.verification = True
    discovery = Discovery.bind(search, "", ["mean"])
    results = {}
    for module, method in [
        ("numpy", "mean"),
        ("statistics", "fmean"),
        ("statistics", "mean"),
    ]:
        source = (
            f"import {module}\ndef average(xs): return float({module}.{method}(xs))"
        )
        original = await python_observe(spec, source, seeds)
        assert original == [exact(row) for (row,) in seeds], original
        results[module + "." + method] = await discovery.probe(
            search, "mean", source, "live"
        )
    assert all(v is not None for v in results.values())
    print(
        json.dumps(
            {
                "numpy": numpy.__version__,
                "python": sys.version.split()[0],
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
