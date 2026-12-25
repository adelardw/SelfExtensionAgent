"""Cross-check the runtime graph kernel against walks over the unmodified tree."""

import json
from collections import Counter
from itertools import product
from types import SimpleNamespace

from src.coding.swarm import inspect_swarm
from src.coding.topology import plan


def subscriptions():
    """Run each public link toggle through the production tool with in-memory persistence."""
    ids = ("main", "a", "b", "c")
    nodes = {
        k: SimpleNamespace(
            id=k,
            depth=int(k != "main"),
            parent="main" if k != "main" else "",
            context="auto",
            tools={"context"},
            following=[],
        )
        for k in ids
    }
    scheduler = SimpleNamespace(nodes=nodes, persist=lambda: None)
    ws = SimpleNamespace(orchestrator=SimpleNamespace(scheduler=scheduler))
    edges = [(x, y) for x in ids for y in ids if x != y]
    states = 1 << len(edges)
    for mask in range(states):
        chosen = {e for i, e in enumerate(edges) if mask & (1 << i)}
        for x in ids:
            nodes[x].following = [y for y in ids if (x, y) in chosen]
        for x, y in edges:
            ws.owner_id = x
            old = nodes[x].following.copy()
            op = "unfollow" if (x, y) in chosen else "follow"
            inspect_swarm(ws, {"action": op, "root": y})
            observed = {(k, v) for k in ids for v in nodes[k].following}
            if observed != chosen ^ {(x, y)} or any(
                nodes[k].parent != ("main" if k != "main" else "") for k in ids
            ):
                raise AssertionError(("incorrect communication update", mask, x, y))
            nodes[x].following = old
    return {"communication_graphs": states, "toggles": states * len(edges)}


def ancestors(parents, v):
    seen = set()
    while v:
        if v in seen:
            return None
        seen.add(v)
        v = parents[v]
    return seen


def check(parents, changes, limit, expected):
    try:
        certificate = plan(parents, changes, limit)
    except ValueError:
        if expected:
            raise AssertionError(("false rejection", changes)) from None
        return False
    if not expected:
        raise AssertionError(("false acceptance", changes))
    if certificate.get("main") != 0 or certificate.keys() != parents.keys():
        raise AssertionError("Invalid root or missing nodes")
    for v, owner in (parents | changes).items():
        if v != "main" and certificate[v] != certificate[owner] + 1:
            raise AssertionError(("wrong depth", v))
    return True


def audit():
    ids = ("main", "a", "b", "c", "d")
    counts = Counter()
    for assignment in product(ids, repeat=len(ids) - 1):
        tree = dict(zip(ids, ("", *assignment), strict=True))
        walks = {v: ancestors(tree, v) for v in ids}
        counts["assignments"] += 1
        if None in walks.values():
            continue
        counts["trees"] += 1
        for source, target in product(ids[1:], ids):
            accepted = check(tree, {source: target}, 4, source not in walks[target])
            counts["accepted" if accepted else "rejected"] += 1
    n = 10_000
    star = {"main": "", **{str(i): "main" for i in range(1, n)}}
    chain = {str(i): str(i - 1) for i in range(2, n)}
    check(star, chain, n - 1, True)
    check(star, chain, n - 2, False)
    check(star | chain, {"1": str(n - 1)}, n, False)
    check(star | chain, {"1": "main", **dict.fromkeys(chain, "main")}, 1, True)
    return dict(counts, scale_nodes=n, scale_checks=4, **subscriptions())


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
