"""One common random order of tests. Exact expectation over all permutations.

At cap k, choose the first eligible draft surviving the first k labels.
Fetch a new row only after a rejection, caching labels across rows. The
first surviving row can still be wrong. No assumption of independent errors.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations

if __package__:
    from .audit import audit_cost, survival
    from .report import read, require
else:
    from audit import audit_cost, survival
    from report import read, require


def expected(rows, truth, strict, limit):
    n = len(truth)
    length = min(n, limit)
    misses = [
        {j for j, v in enumerate(row) if v != truth[j]}
        for row in rows
        if row is not None
    ]

    # Inclusion-exclusion. A subset survives together iff all its error
    # positions were missed. The events need not be independent.
    def union(prefix, f):
        result = Fraction()
        for size in range(1, len(prefix) + 1):
            for subset in combinations(prefix, size):
                result += (-1) ** (size + 1) * f(n, len(set.union(*subset)), length)
        return result

    spent = union(misses, audit_cost)
    before = success = calls = Fraction()
    eligible = 0
    for i, row in enumerate(rows):
        calls += 1 - before
        if row is not None:
            eligible += 1
            now = union(misses[:eligible], survival)
            if row == truth and strict[i]:
                success += now - before
            before = now
    return Counter(
        calls=calls,
        labels=spent,
        strict=success,
        false=before - success,
        abstain=1 - before,
    )


def replay(root):
    rows = read(root + "grades.json")
    results = {}
    for cap in (1, 2, 4, 8, "all"):
        stats = Counter()
        for task in rows.values():
            for bank in task["banks"].values():
                *sig, truth = bank["classes"]
                stats.update(
                    expected(
                        sig,
                        truth,
                        bank["held_matches"],
                        len(truth) if cap == "all" else cap,
                    )
                )
        results[str(cap)] = {k: round(float(x), 6) for k, x in stats.items()}
    uniform = read(root + "report.json")["summary"]["graded"]
    for k, ref in [
        ("strict", "uniform"),
        ("false", "uniform_false"),
        ("abstain", "uniform_abstain"),
    ]:
        require(results["1"][k] == uniform[ref], "single-query drift")
    require(results["all"]["strict"] == uniform["all_labels"], "all-label drift")
    return results


def main():
    return {"initial": replay(""), "replication": replay("replication/")}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
