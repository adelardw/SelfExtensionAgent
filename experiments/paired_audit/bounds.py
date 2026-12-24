"""Independent finite certificate checker. LP is needed only to rediscover witnesses."""

import argparse
import json
from fractions import Fraction
from functools import cache
from itertools import permutations
from math import lcm
from pathlib import Path

HERE = Path(__file__).resolve().parent
BITS = (1, 2, 4, 8, 16)
ROWS = range(32)
WITNESS = {3: 1, 5: 2, 10: 6, 20: 5}


def gap(row):
    return int(bool(row & 7)) - int(bool(row & 25))


@cache
def branches(seen, hits, allow_side_tests=False):
    """Derive relevance from the truth table, independently of audit.state."""
    rows = [r for r in ROWS if r & seen == hits]
    if len(set(map(gap, rows))) == 1:
        return ()
    return tuple(
        b
        for b in BITS
        if not seen & b
        and (allow_side_tests or any(gap(r) != gap(r ^ b) for r in rows))
    )


@cache
def trees(seen=0, hits=0, allow_side_tests=False):
    """Cost vector in increasing compatible row order, including repeated vectors."""
    rows = [r for r in ROWS if r & seen == hits]
    allowed = branches(seen, hits, allow_side_tests)
    if not allowed:
        return ((seen.bit_count(),) * len(rows),)
    out = []
    for bit in allowed:
        for a in trees(seen | bit, hits, allow_side_tests):
            for b in trees(seen | bit, hits | bit, allow_side_tests):
                halves = (iter(a), iter(b))
                out.append(tuple(next(halves[int(bool(bit & r))]) for r in rows))
    return tuple(out)


def fixed_cost(order, row):
    seen = 0
    for bit in order:
        if bit in branches(seen, seen & row):
            seen |= bit
    if branches(seen, seen & row):
        raise ValueError("Invalid fixed order")
    return seen.bit_count()


def fixed_vectors():
    return [tuple(fixed_cost(order, i) for i in ROWS) for order in permutations(BITS)]


# (ratio numerator, denominator, offset, disagreement penalty, tight witness)
# The inequality is den * F + penalty * 1[gap != 0] <= num * T + offset.
CASES = {
    "half": (29, 24, 12, 24, {2: 4, 12: 3, 21: 1}),
    "threeQuarters": (61, 56, 60, 80, {2: 4, 8: 8, 12: 3, 21: 1}),
}


def discover(adaptive, fixed, num=23, den=18, offset=0, penalty=0):
    from scipy.optimize import linprog

    unique = sorted(set(fixed))
    by_tree = {}
    for t in sorted(set(adaptive)):
        # Feasibility, not an objective computed in floating point.
        lp = linprog(
            [0] * len(unique),
            list(zip(*unique)),
            [
                (num * k + offset - penalty * (gap(i) != 0)) / den
                for i, k in enumerate(t)
            ],
            [[1] * len(unique)],
            [1],
            method="highs",
        )
        if not lp.success:
            raise ValueError(lp.message)
        weights = [Fraction(x).limit_denominator(10000) for x in lp.x]
        denominator = lcm(*(x.denominator for x in weights))
        by_tree[t] = [
            [int(w * denominator), fixed.index(v)] for w, v in zip(weights, unique) if w
        ]
    return [by_tree[t] for t in adaptive]


def expected(v):
    return sum(v[i] * w for i, w in WITNESS.items())


def check(adaptive, fixed, mixtures):
    if (len(adaptive), len(fixed), len(mixtures)) != (2080, 120, 2080):
        raise ValueError("Incomplete enumeration")
    if min(map(expected, adaptive)) != 36 or min(map(expected, fixed)) != 46:
        raise ValueError("Lower witness failed")
    for t, mix in zip(adaptive, mixtures, strict=True):
        if not mix or any(
            type(w) is not int
            or w <= 0
            or type(i) is not int
            or not 0 <= i < len(fixed)
            for w, i in mix
        ):
            raise ValueError("Invalid mixture")
        total = sum(w for w, _ in mix)
        for row in ROWS:
            if 18 * sum(w * fixed[i][row] for w, i in mix) > 23 * total * t[row]:
                raise ValueError("Invalid upper certificate")


def expanded_check(adaptive):
    """Permit probing even logically irrelevant variables for side information."""
    expanded = set(trees(0, 0, True))
    # Intersect precomputed bitsets of pointwise dominating admissible policies.
    unique = sorted(set(adaptive))
    cover = [
        [sum(1 << j for j, t in enumerate(unique) if t[i] <= k) for k in range(6)]
        for i in ROWS
    ]
    for v in expanded:
        candidates = (1 << len(unique)) - 1
        for i, k in enumerate(v):
            candidates &= cover[i][k]
        if not candidates:
            raise ValueError("Uncovered tree with side tests")
    print(
        f"Also checked {len(trees(0, 0, True))} trees allowing side tests, {len(expanded)} unique."
    )


def check_cases(a, f, conditional):
    if set(conditional) != set(CASES):
        raise ValueError("Missing conditional certificate")
    for name, (num, den, offset, penalty, example) in CASES.items():

        def best(vectors, example=example):
            return min(sum(v[i] * w for i, w in example.items()) for v in vectors)

        if (
            best(a) != den
            or best(f) != num
            or sum((penalty * (gap(i) != 0) - offset) * w for i, w in example.items())
            != 0
        ):
            raise ValueError("Invalid disagreement witness")
        for t, m in zip(a, conditional[name], strict=True):
            if not m or any(
                type(w) is not int
                or w <= 0
                or type(j) is not int
                or not 0 <= j < len(f)
                for w, j in m
            ):
                raise ValueError("Invalid conditional mixture")
            for i in ROWS:
                if (
                    sum(
                        w
                        * (
                            den * f[j][i]
                            + penalty * (gap(i) != 0)
                            - offset
                            - num * t[i]
                        )
                        for w, j in m
                    )
                    > 0
                ):
                    raise ValueError("Invalid conditional inequality")
        print(name, num, den, "certified")
    diff = [i for i in ROWS if gap(i) != 0]
    if {tuple(v[i] for i in diff) for v in a} != {tuple(v[i] for i in diff) for v in f}:
        raise ValueError("Disagreement-only costs mismatch")


def render(mixtures, name="witnesses"):
    # Small definitions keep Lean's elaborator stack bounded.
    groups = []
    lines = []
    for j in range(0, len(mixtures), 32):
        block = f"{name}Block{j // 32}"
        groups.append(block)
        lines.append(f"def {block} : List Mix := [")
        lines.append(
            ",\n".join(
                "  [" + ",".join(f"({w},{i})" for w, i in m) + "]"
                for m in mixtures[j : j + 32]
            )
        )
        lines.append("]")
    lines += [
        f"def {name} : List Mix := [",
        ", ".join(groups),
        "].flatten",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--discover", action="store_true", help="re-solve LPs with SciPy"
    )
    parser.add_argument("--emit", action="store_true", help="write Lean witness table")
    args = parser.parse_args()
    a, f = trees(), fixed_vectors()
    cert = HERE / "mixtures.json"
    mixes = discover(a, f) if args.discover else json.loads(cert.read_text())
    other = HERE / "conditional.json"
    conditional = (
        {name: discover(a, f, *args_[:4]) for name, args_ in CASES.items()}
        if args.discover
        else json.loads(other.read_text())
    )
    check_cases(a, f, conditional)
    check(a, f, mixes)
    expanded_check(a)
    if args.discover:
        other.write_text(json.dumps(conditional, separators=(",", ":")) + "\n")
        cert.write_text(json.dumps(mixes, separators=(",", ":")) + "\n")
    model = HERE / "Mixtures.lean"
    header = (
        "-- Exact upper witnesses. Regenerate with bounds.py --emit.\n"
        "import Std\n\nnamespace Paired\n\nabbrev Mix := List (Nat × Nat)\n"
    )
    text = (
        header
        + render(mixes)
        + "".join("\n" + render(conditional[k], k) for k in CASES)
        + "end Paired\n"
    )
    if args.emit:
        model.write_text(text)
    elif model.read_text() != text:
        raise SystemExit("Lean input mismatch")
    print(
        f"Pointwise upper bound 23/18, tight at 46/36. {len(a)} trees, {len(f)} orders."
    )
