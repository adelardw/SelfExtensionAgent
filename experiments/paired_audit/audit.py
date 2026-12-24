"""Exact per-instance signed coverage audits. Standard library only."""

import argparse
import json
from collections import Counter
from functools import cache
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
BITS = (1, 2, 4, 8, 16)
ALL = sum(BITS)
ROWS = range(ALL + 1)


def partitions():
    for shared in BITS:
        for i, j in combinations((b for b in BITS if b != shared), 2):
            left = i | j
            right = ALL ^ left ^ shared
            if left < right:
                yield shared, left, right


def delta(split, row):
    shared, left, right = split
    return int(bool(row & (shared | left))) - int(bool(row & (shared | right)))


def certificate(split, row):
    """Minimum witness size, obtainable only with hindsight."""
    shared, left, right = split
    if row & shared:
        return 1
    if row & left and row & right:
        return 2
    return 4  # all four private failures, or one hit and three opposing failures


@cache
def state(split, seen, hits):
    """Return determined gap (or None), plus still relevant probes."""
    shared, left, right = split
    if hits & shared or (hits & left and hits & right):
        return 0, ()
    unseen = ALL ^ seen
    a = 0 if hits & left else unseen & left
    b = 0 if hits & right else unseen & right
    if not (a | b):
        if not hits:
            return 0, ()
        if not (unseen & shared):
            return delta(split, hits), ()
    relevant = a | b | (unseen & shared)
    return None, tuple(bit for bit in BITS if relevant & bit)


def run(split, row, policy):
    """Only the simulator reads the row. The policy sees the transcript."""
    seen = hits = 0
    while True:
        verdict, choices = state(split, seen, hits)
        if verdict is not None:
            if verdict != delta(split, row):
                raise ValueError("Invalid stopping certificate")
            return seen.bit_count()
        bit = (
            policy[seen, hits]
            if isinstance(policy, dict)
            else next(i for i in policy if i in choices)
        )
        if bit not in choices:
            raise ValueError("Inadmissible query")
        seen |= bit
        hits |= bit & row


@cache
def compatible(seen, hits):
    return tuple(i for i in ROWS if i & seen == hits)


def tree(split, histogram):
    """Minimize total weighted probes over admissible adaptive policies."""
    decisions = {}

    @cache
    def cost(seen, hits):
        _, choices = state(split, seen, hits)
        if not choices:
            return 0
        mass = sum(histogram[i] for i in compatible(seen, hits))
        future, bit = min(
            (cost(seen | q, hits) + cost(seen | q, hits | q), q) for q in choices
        )
        decisions[seen, hits] = bit
        return mass + future

    optimum = cost(0, 0)
    cost.cache_clear()
    return optimum, decisions


def dot(counts, values):
    return sum(a * b for a, b in zip(counts, values, strict=True))


@cache
def orders(split):
    return tuple(
        (order, tuple(run(split, i, order) for i in ROWS))
        for order in permutations(BITS)
    )


def fixed(split, histogram):
    return min((dot(histogram, costs), order) for order, costs in orders(split))


def compare(split, train, test):
    weights = tuple(n + 1 for n in train)
    _, adaptive = tree(split, weights)
    _, static = fixed(split, weights)
    common = (split[0],) + tuple(i for i in BITS if i != split[0])
    oracle, _ = tree(split, test)
    offline, _ = fixed(split, test)
    costs = Counter(full=5 * sum(test), hindsight_tree=oracle, hindsight_fixed=offline)
    for i, count in enumerate(test):
        a, b = run(split, i, adaptive), run(split, i, static)
        costs["adaptive"] += count * a
        costs["fixed"] += count * b
        costs["common_first"] += count * run(split, i, common)
        costs["certificate"] += count * certificate(split, i)
        costs["tie" if a == b else "saved" if a < b else "lost"] += count
        costs["comparisons"] += count
        costs["equal_gap" if delta(split, i) == 0 else "nonzero_gap"] += count
    if not (
        costs["certificate"] <= oracle <= min(offline, costs["adaptive"])
        and offline <= min(costs["fixed"], costs["common_first"])
    ):
        raise ValueError("Invalid audit bound")
    return costs


def evaluate(groups):
    if len(groups) < 2 or any(
        len(row) != 32 or sum(row) == 0 or any(type(n) is not int or n < 0 for n in row)
        for row in groups.values()
    ):
        raise ValueError("Invalid training or held-out group")
    folds = {}
    totals = Counter()
    parts = {}
    for key, test in sorted(groups.items()):
        train = tuple(
            sum(row[i] for other, row in groups.items() if other != key) for i in ROWS
        )
        fold = Counter()
        for split in partitions():
            result = compare(split, train, test)
            fold.update(result)
            parts.setdefault("-".join(map(str, split)), Counter()).update(result)
        totals.update(fold)
        folds[key] = dict(fold)
    return {
        "tasks": sum(map(sum, groups.values())),
        "totals": dict(totals),
        "folds": folds,
        "partitions": parts,
        "errors": 0,
        "macro_saved_per_pair": round(
            mean(
                (f["fixed"] - f["adaptive"]) / f["comparisons"] for f in folds.values()
            ),
            8,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create the results file")
    args = parser.parse_args()
    data = json.loads((HERE / "histograms.json").read_text())
    output = {k: evaluate(v["histograms"]) for k, v in data.items()}
    for key, result in output.items():
        print(key, result["totals"], result["macro_saved_per_pair"])
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    target = HERE / "results.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Results mismatch")


if __name__ == "__main__":
    main()
