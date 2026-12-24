"""Small exact oracle plus a sparse union structure for online scheduling."""

from itertools import combinations, product
from math import prod

from src.harness.swarm import Groups


def project(row, indices):
    return tuple(row[i] for i in indices)


def factor(names, domains, table, *, limit=1000000):
    """Boolean oracle over a declared, complete and bounded product only."""
    n = len(names)
    if not n or n != len(set(names)) or len(domains) != n or not all(domains):
        raise ValueError("invalid axes")
    domains = tuple(tuple(dict.fromkeys(d)) for d in domains)
    size = prod(map(len, domains))
    if n > 20 or size * 2**n > limit:
        raise ValueError("use sparse routing, exact audit too large")
    if len(table) != size or any(
        type(table.get(x)) is not bool for x in product(*domains)
    ):
        raise ValueError("incomplete or unknown verdicts")
    good = {x for x in table if table[x]}
    if not good:
        return None
    groups = Groups(names)
    axes = range(n)
    projections = {(): {()}}
    conflicts = []
    for width in range(1, n + 1):
        for scope in combinations(axes, width):
            valid = {project(x, scope) for x in good}
            projections[scope] = valid
            if width == 1:
                continue
            for values in product(*(domains[i] for i in scope)):
                if values in valid:
                    continue
                if all(
                    values[:j] + values[j + 1 :]
                    in projections[scope[:j] + scope[j + 1 :]]
                    for j in range(width)
                ):
                    edge = project(names, scope)
                    groups.join(edge)
                    conflicts.append((edge, values))
    blocks = groups.blocks()
    # Independent executable certificate of lossless composition.
    if prod(len(projections[tuple(names.index(k) for k in b)]) for b in blocks) != len(
        good
    ):
        raise AssertionError("spurious recombinations")
    return blocks, conflicts


def messages(good, scope):
    """Minimal message classes on feasible partials, for this fixed recipient test."""
    rest = tuple(i for i in range(len(next(iter(good)))) if i not in scope)
    signatures = {}
    for row in good:
        signatures.setdefault(project(row, scope), set()).add(project(row, rest))
    return {x: frozenset(sig) for x, sig in signatures.items()}
