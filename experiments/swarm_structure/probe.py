"""Public swap probes, assuming a fixed deterministic checker and trusted successes."""

from itertools import permutations

from .boundaries import Groups


def challenge(accepted, blocks, verify, budget):
    """Bound attempted swaps, including duplicates. Never certify from exhaustion."""
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    indices = sorted(k for b in blocks for k in b)
    if indices != list(range(len(indices))) or not all(blocks):
        raise ValueError("not a partition")
    known = set(accepted)
    if any(len(r) != len(indices) for r in known):
        raise ValueError("inconsistent witness")
    attempts = 0
    for a, b in permutations(sorted(known), 2):
        for block in blocks:
            if attempts == budget:
                return None, attempts
            attempts += 1
            hybrid = list(a)
            for i in block:
                hybrid[i] = b[i]
            row = tuple(hybrid)
            if row in known:
                continue
            ok = verify(row)
            if ok is False:
                return (a, b, block, row), attempts
            if ok is not True:
                return None, attempts
            known.add(row)
    return None, attempts


def coordinate(names, successes, verify, budget):
    """Conservative merge of all differing blocks after a failed swap."""
    if (
        not names
        or len(set(names)) != len(names)
        or type(budget) is not int
        or budget < 0
    ):
        raise ValueError("invalid contract")
    groups = Groups(range(len(names)))
    witnesses = []
    known = set(successes)
    while budget and len(groups.blocks()) > 1:
        witness, used = challenge(known, groups.blocks(), verify, budget)
        budget -= used
        if not witness:
            break
        a, b, block, failed = witness
        changed = tuple(i for i in range(len(names)) if a[i] != b[i])
        groups.join(changed)
        witnesses.append((changed, block, a, b, failed))
    return tuple(tuple(names[i] for i in g) for g in groups.blocks()), witnesses
