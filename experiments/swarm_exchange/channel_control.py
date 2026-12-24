"""Finite information control, not an LLM score. Enumerate all affine maps mod 5.

Two probes observe f(0) and f(1) from a black box. The next solver enumerates
candidates consistent with its actual context. The evaluator alone sees the
full table. Use identical acquisition, role order and final solver throughout.
"""

import asyncio
import json
from itertools import product

from src.harness.failure_feedback import symptom
from src.harness.recursive import Candidate, Recursive

P = 5
SPACE = list(product(range(P), repeat=2))


def f(h, x):
    a, b = h
    return (a * x + b) % P


def fit(points):
    return next(h for h in SPACE if all(f(h, x) == y for x, y in points))


def solve_packet(packet):
    observations = []
    if "failure" in packet:
        observations.append(symptom(packet["failure"]))
    peer = packet.get("possible_issues", {}).get("peer_evidence")
    if peer:
        observations.append(peer["symptom"])
    # The diagnostic carries the input and measured output (not a program).
    points = [
        (int(o["actual"]), int(o["expected"]))
        for o in observations
        if o["kind"] == "numeric"
    ]
    return fit(points), len(set(points))


async def trial(h, mode):
    controller = Recursive(4, depth=2, width=2, exchange=mode)
    probes = []
    prediction = None
    seen = 0

    async def dispatch(parent, jobs):
        nonlocal prediction, seen
        if not probes:
            for x in range(2):
                probes.append(
                    Candidate(
                        f"probe{x}",
                        f"query({x})",
                        False,
                        f"E ACTUAL: {x}\nE DESIRED: {f(h, x)}",
                    )
                )
            return probes
        prediction, seen = solve_packet(jobs[0].context)
        ok = all(f(prediction, x) == f(h, x) for x in range(P))
        return [Candidate("fit", str(prediction), ok, "mismatch")]

    # Fixed schedule for the channel ablation. One unspent slot is reserved
    # because the recursive controller retains a final root call.
    await controller.solve(
        Candidate("main", "unknown", False, "unknown"),
        dispatch,
        capacity=lambda _: 2 if not probes else int(prediction is None),
        choose=lambda parent, anchor, jobs: (
            jobs if not probes else [next(j for j in jobs if j.role == "repair")]
        ),
    )
    assert len(probes) == 2 and prediction is not None and controller.left == 1
    return prediction == h, seen


async def run():
    report = {}
    for mode in ("isolated", "horizontal", "vertical", "both"):
        results = [await trial(h, mode) for h in SPACE]
        report[mode] = {
            "n": len(results),
            "correct": sum(ok for ok, _ in results),
            "distinct_inputs": sorted({n for _, n in results}),
        }
    report["single_shared"] = {
        "n": len(SPACE),
        "correct": sum(fit([(x, f(h, x)) for x in range(2)]) == h for h in SPACE),
        "distinct_inputs": [2],
    }
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2, sort_keys=True))
