"""Offline baseline for independent exact equality probes over a finite domain."""


def resolve(domain, size, probes):
    """Each probe supplies a candidate and the complete failing indices.

    The caller must guarantee one true value per position and exact pointwise
    comparisons. The result is deliberately undefined for ambiguous observations.
    """
    universe = set(domain)
    if type(size) is not int or size < 1 or not universe:
        raise ValueError("empty problem")
    possible = [universe.copy() for _ in range(size)]
    for guess, failed in probes:
        if len(guess) != size or not set(guess) <= universe:
            raise ValueError("invalid candidate")
        if failed is None:
            raise ValueError("incomplete observations")
        failed = tuple(failed)
        if any(type(i) is not int or not 0 <= i < size for i in failed):
            raise ValueError("incomplete or invalid observations")
        bad = set(failed)
        for i, value in enumerate(guess):
            if i in bad:
                possible[i].discard(value)
            else:
                possible[i].intersection_update({value})
    if any(not s for s in possible):
        raise ValueError("contradiction")
    if any(len(s) != 1 for s in possible):
        raise ValueError("ambiguous")
    return tuple(s.pop() for s in possible)
