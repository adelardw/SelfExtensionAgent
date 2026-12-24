"""Exact toy experiment: q binary questions about an unknown q-bit identifier.

Optimize over all reachable splits of the possible answers for q <= 4.
The two question sets have the same maximum depth and reply alphabet.
The solver never receives the target, only a chosen query's Boolean outcome.
"""

import json
from functools import lru_cache
from pathlib import Path


def optimum(n, q, queries):
    @lru_cache(None)
    def dp(alive, left):
        if not alive or not left:
            return int(bool(alive))
        best = 1
        for mask in queries:
            yes, no = alive & mask, alive & ~mask
            if yes and no:
                best = max(best, dp(yes, left - 1) + dp(no, left - 1))
        return best

    return dp((1 << n) - 1, q)


def check(q):
    n = 2**q
    equality = [1 << x for x in range(n)]
    bits = [sum(1 << x for x in range(n) if x & (1 << pos)) for pos in range(q)]
    observed = [optimum(n, q, queries) for queries in ([], equality, bits)]
    expected = [1, q + 1, n]
    if observed != expected:
        raise ValueError((q, observed))
    return {
        "queries": q,
        "states": n,
        "no_tool": observed[0],
        "equality": observed[1],
        "coordinate": observed[2],
    }


if __name__ == "__main__":
    results = [check(q) for q in range(5)]
    path = Path(__file__).with_suffix(".json")
    if path.exists() and results != json.loads(path.read_bytes()):
        raise ValueError("Archived toy result differs")
    print(json.dumps(results, indent=2))
