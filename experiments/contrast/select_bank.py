"""One label shared across a bank. Neither probe choice nor voting sees labels."""

from collections import Counter
from itertools import combinations


def choose(signatures):
    """Rows are per-program sequences of hashable output classes, or None."""
    usable = [i for i, row in enumerate(signatures) if row is not None]
    if not usable:
        return None, None, []
    n = len(signatures[usable[0]])
    if not n or any(len(signatures[i]) != n for i in usable):
        raise ValueError("inconsistent probes")
    columns = [Counter(signatures[i][j] for i in usable) for j in range(n)]
    separation = [sum(a * b for a, b in combinations(c.values(), 2)) for c in columns]
    best = max(range(n), key=separation.__getitem__)
    vote = max(usable, key=lambda i: sum(c[x] for c, x in zip(columns, signatures[i])))
    return best, vote, separation


def decide(signatures, query):
    """The callback reveals only matching indices at a purchased probe."""
    j, _, _ = choose(signatures)
    if j is None:
        return None
    good = set(query(j))
    return next(
        (i for i, row in enumerate(signatures) if row is not None and i in good), None
    )
