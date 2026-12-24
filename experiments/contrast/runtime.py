"""Check the real Recursive early exit on an immutable proposal stream, without inference."""

import asyncio
import json
from collections import Counter

from src.harness.recursive import Candidate, Recursive

from .report import read, require


async def replay(root):
    totals = Counter()
    for task in read(root + "grades.json").values():
        for bank in task["banks"].values():
            sig = bank["classes"][:3]
            truth = bank["classes"][-1]
            n = 0

            def load(sig=sig, truth=truth):
                nonlocal n
                i = n
                n += 1
                row = sig[i]
                # Opaque keys only, no test answers. Missing slots consume budget.
                return Candidate(
                    "main" if not i else f"w{i}",
                    f"candidate-{i}",
                    row == truth,
                    ""
                    if row == truth
                    else ("unavailable" if row is None else "failed panel"),
                )

            async def dispatch(parent, jobs):
                require(len(jobs) == 1, "one slot")
                return [load()]

            solver = Recursive(2, depth=2, width=1, exchange="auto")
            result = await solver.solve(load(), dispatch, capacity=lambda _: 1)
            first = next((i for i, row in enumerate(sig) if row == truth), None)
            require(n == (3 if first is None else first + 1), "unexpected spend")
            require(
                (
                    result is None
                    if first is None
                    else result.source == f"candidate-{first}"
                ),
                "wrong draft",
            )
            totals["banks"] += 1
            totals["calls"] += n
            totals["groups"] += sum(e["kind"] == "group" for e in solver.events)
            totals["no_delegation"] += int(n == 1)
            if result is not None:
                totals["strict" if bank["held_matches"][first] else "false"] += 1
    return totals


async def main():
    return {"initial": await replay(""), "replication": await replay("replication/")}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2, sort_keys=True))
