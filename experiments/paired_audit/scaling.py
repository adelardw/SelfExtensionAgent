"""Constructive lower bounds. Enumerate support points, never a dense matrix."""

import json
from itertools import product


def simulate(kind, groups, m):
    """Report summed probe counts on uniformly weighted support points."""
    if groups < 2 or m < 2 or (kind == "side" and groups != 2):
        raise ValueError("Invalid construction")
    if kind == "blocks":
        sizes = [m**j for j in range(1, groups + 1)]
        rows = product(range(m), repeat=groups)
    elif kind == "side":
        sizes = [m + 1, 2**m]
        rows = product(range(2), repeat=m)
    else:
        raise ValueError("Unknown construction")
    last = []
    adaptive = 0
    static = 0
    for digits in rows:
        # Construct the private hit sets first. The adaptive policy below
        # only receives one Boolean answer per probe.
        if kind == "blocks":
            hits, index = [], 0
            for digit in digits:
                index = index * m + digit
                hits.append({index})
        else:
            index = sum(bit << i for i, bit in enumerate(digits))
            hits = [{0} | {j + 1 for j, bit in enumerate(digits) if bit}, {index}]

        def ask(group, q, observed=hits):
            if not 0 <= q < sizes[group]:
                raise ValueError("Invalid query")
            return q in observed[group]

        prefix = 0
        if kind == "blocks":
            for group in range(groups):
                for q in range(prefix * m, (prefix + 1) * m):
                    adaptive += 1
                    if ask(group, q):
                        prefix = q
                        break
                else:
                    raise ValueError("Support violated, full fallback required")
        else:
            if not ask(0, 0):
                raise ValueError("Missing sentinel")
            predicted = sum(ask(0, j + 1) << j for j in range(m))
            if not ask(1, predicted):
                raise ValueError("Support violated, full fallback required")
            adaptive += m + 2
        # Hits in each private group are uniform singletons except for
        # the side channel, where the sentinel is optimal in first place.
        static += sum(min(h) + 1 for h in hits)
        last.append(min(hits[-1]) + 1)
    if sorted(last) != list(range(1, sizes[-1] + 1)):
        raise ValueError("Last group is not a uniform permutation")
    return {
        "mechanism": kind,
        "groups": groups,
        "m": m,
        "n": sum(sizes),
        "rows": len(last),
        "fixed_optimum": static,
        "adaptive_feasible": adaptive,
        "final_group_rank_floor": sum(last),
    }


def table():
    return [simulate("blocks", g, m) for g in (2, 3, 4) for m in (2, 4, 8, 16)] + [
        simulate("side", 2, m) for m in (2, 4, 8, 12, 16)
    ]


if __name__ == "__main__":
    print(json.dumps(table(), indent=2))
