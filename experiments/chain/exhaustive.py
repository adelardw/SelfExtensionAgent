"""Cross-check the runtime's two closures against Boolean matrix reachability."""

import json
from itertools import combinations
from types import SimpleNamespace as NS

from src.harness.chain import RecoveryChain


def verify(n):
    edges = list(combinations(range(n), 2))
    tags = list(range(n))
    count = 0
    for bits in range(1 << len(edges)):
        needs = {k: [] for k in tags}
        reach = [1 << k for k in tags]
        for j, (u, v) in enumerate(edges):
            if bits >> j & 1:
                needs[v].append(u)
                reach[u] |= 1 << v
        for k in tags:
            for i in tags:
                if reach[i] >> k & 1:
                    reach[i] |= reach[k]
        g = NS(plan={k: {"needs": needs[k]} for k in reversed(tags)})
        chain = RecoveryChain(g, None)
        for mask in range(1 << n):
            selected = {i for i in tags if mask >> i & 1}
            up = {i for i in tags if mask & reach[i]}
            down = {j for j in tags if any(reach[i] >> j & 1 for i in selected)}
            if (
                chain.closure(selected) != down
                or chain.closure(selected, upstream=True) != up
            ):
                raise ValueError((n, bits, mask))
            count += 1
    return {"size": n, "ordered_graphs": 1 << len(edges), "root_sets_checked": count}


if __name__ == "__main__":
    print(json.dumps([verify(n) for n in range(1, 6)], indent=2))
