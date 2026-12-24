"""Diagnostic controls only. All variants pass their own published example."""

import asyncio
import json

from src.harness.independent import laws
from src.harness.representation_runtime import run_one
from src.runtime import hitl

CONTROLS = [
    (
        "For all integers x, f(x) = x*x - x.",
        "assert f(2)==2",
        "def f(x): return x*(x-1)",
        "def f(x): return x",
    ),
    (
        "f is permutation invariant.",
        "assert f([2,4,3])==2",
        "def f(xs): return min(xs)",
        "def f(xs): return xs[0]",
    ),
    (
        "f must not mutate its inputs.",
        "assert f([2,1])==[1,2]",
        "def f(xs): return sorted(xs)",
        "def f(xs): xs.sort(); return xs",
    ),
    (
        "f is permutation invariant.",
        "assert f([1,3,7])==11",
        "def f(xs): return sum(xs)",
        "def f(xs): return sum(xs) if xs else 1",
    ),
]


async def main():
    hitl.set_work_mode("auto")
    out = []
    for contract, public, reference, mutant in CONTROLS:
        ((probe, kind),) = laws("f.py", contract, [public]).items()
        for src in (reference, mutant):
            if await run_one("f.py", src, "from f import f\n" + public) is not True:
                raise ValueError("Invalid fixture")
        valid = await run_one("f.py", reference, probe)
        actual = await run_one("f.py", mutant, probe)
        if valid is not True or actual is None:
            raise ValueError("Invalid measurement")
        out.append(
            {"law": kind, "reference_passes": valid, "mutant_rejected": not actual}
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
