"""Exact finite decision audit. No model calls, no execution of generated code."""

from __future__ import annotations

import json
import random
from functools import cache
from hashlib import sha256
from itertools import combinations, islice, pairwise
from math import comb
from pathlib import Path

from experiments.feedback_timing import pruning as solver

HERE = Path(__file__).resolve().parent
PRICE = (1, 0, 4, 16)
ARMS = solver.MODES
LIMIT = 128
QUESTIONS = tuple(range(10))


def check_inputs():
    for line in (HERE / "design.sha256").read_text().splitlines():
        h, name = line.split()
        if sha256((HERE / name).read_bytes()).hexdigest() != h:
            raise ValueError(f"Input changed: {name}")


def digest(x):
    return sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def question(spec, q):
    b, c, w = spec["bins"], spec["capacity"], spec["weights"]
    if q == 0:
        return b >= 6
    if q == 1:
        return b % 2 == 1
    if q == 2:
        return c >= 26
    if q == 3:
        return min(w) == 1
    if q == 4:
        return 4 * max(w) > 3 * c
    if q == 5:
        return sum(x <= 2 for x in w) >= b
    if q == 6:
        return len(set(w)) >= b
    if q == 7:
        return sum(2 * x > c for x in w) >= 2
    if q == 8:
        return 5 * sum(sorted(w, reverse=True)[:b]) > 3 * b * c
    if q == 9:
        return any(x + y == c for x, y in combinations(w, 2))
    raise ValueError(q)


def signature(spec):
    return spec["capacity"], tuple(sorted(spec["weights"]))


def generate(train):
    used = {
        signature(row["spec"])
        for part in json.loads(solver.search.OLD.read_text()).values()
        for row in part["inputs"]
    }
    used.update(signature(s) for _, s in solver.search.tasks())
    used.update(map(signature, train))
    for split, size, offset, cuts in [("test", 2400, 21, 2), ("shift", 1200, 31, 3)]:
        data = []
        for i in range(size):
            rng = random.Random(f"fh-budget-1/{split}/{i}")
            b, c = 4 + i % 4, offset + i % 11
            while True:
                w = []
                for _ in range(b):
                    end = [0, *sorted(rng.sample(range(1, c), cuts)), c]
                    w.extend(y - x for x, y in pairwise(end))
                rng.shuffle(w)
                spec = {"bins": b, "capacity": c, "weights": w}
                if signature(spec) not in used:
                    used.add(signature(spec))
                    data.append(spec)
                    break
        yield split, data


def solve(spec, arm, cap):
    # Return charged work, including suffix construction, checks and failed probes.
    if cap < 0:
        raise ValueError("Infeasible path")
    spent = 0
    for spent, (_, _, answer) in enumerate(islice(solver.steps(spec, arm), cap), 1):
        if answer is not None:
            ok, _ = solver.search.consume(spec, iter([answer]), 1)
            if ok != 1:
                raise ValueError("Invalid witness")
            return True, spent
    return False, spent


def observe(spec):
    return tuple(int(question(spec, q)) for q in QUESTIONS)


def measure(specs):
    # Fit and hindsight bounds can use these tables. Deployment cannot.
    return [
        [spent if ok else LIMIT + 1 for ok, spent in (solve(s, a, LIMIT) for a in ARMS)]
        for s in specs
    ]


def choose(candidates):
    return max(candidates, key=lambda x: (x[0], -x[1]))


def fit(features, times, fee, depth, fixed=False):
    """Bitset DP. Each row is a world. A query costs fee *for every row* reaching it."""
    if fee < 0 or depth < 0 or fee * depth > LIMIT:
        raise ValueError("Out of budget")
    if len(features) != len(times):
        raise ValueError("Unpaired observations")
    all_rows = (1 << len(times)) - 1
    signal = [sum(x[q] << i for i, x in enumerate(features)) for q in QUESTIONS]
    success = [
        [
            sum((r[a] <= LIMIT - k * fee) << i for i, r in enumerate(times))
            for a in range(len(ARMS))
        ]
        for k in range(depth + 1)
    ]
    default = max(range(len(ARMS)), key=lambda a: success[0][a].bit_count())

    def leaf(mask, k):
        if not mask:
            return 0, 0, default
        return choose(
            [((mask & bits).bit_count(), 0, a) for a, bits in enumerate(success[k])]
        )

    def branch(mask, q, left, right):
        return (
            left[0] + right[0],
            mask.bit_count() + left[1] + right[1],
            (q, left[2], right[2]),
        )

    @cache
    def adaptive(mask, k):
        candidates = [leaf(mask, k)]
        if k < depth:
            for q, v in enumerate(signal):
                yes, no = mask & v, mask & ~v
                if yes and no:
                    candidates.append(
                        branch(mask, q, adaptive(no, k + 1), adaptive(yes, k + 1))
                    )
        return choose(candidates)

    def blind(mask, k, qs):
        if k == len(qs):
            return leaf(mask, k)
        q = qs[k]
        yes = mask & signal[q]
        return branch(mask, q, blind(mask ^ yes, k + 1, qs), blind(yes, k + 1, qs))

    if fixed:
        return choose(
            [
                blind(all_rows, 0, qs)
                for k in range(depth + 1)
                for qs in combinations(QUESTIONS, k)
            ]
        )
    return adaptive(all_rows, 0)


def execute(spec, tree, fee):
    k = 0
    while isinstance(tree, (tuple, list)):
        q, left, right = tree
        tree = right if question(spec, q) else left
        k += 1
    ok, spent = solve(spec, ARMS[tree], LIMIT - fee * k)
    return int(ok), int(tree), k, spent + k * fee


def score(specs, times, tree, fee):
    rows = [execute(s, tree, fee) for s in specs]
    for (ok, a, k, c), times_i in zip(rows, times, strict=True):
        if c > LIMIT or ok != int(times_i[a] + k * fee <= LIMIT):
            raise ValueError("Counterfactual mismatch")
    return rows


def compare(rows, base):
    wins = losses = 0
    for x, y in zip(rows, base, strict=True):
        wins += x[0] > y[0]
        losses += x[0] < y[0]
    return {
        "solved": sum(r[0] for r in rows),
        "wins": wins,
        "losses": losses,
        "charged": sum(r[3] for r in rows),
        "questions": sum(r[2] for r in rows),
        "labels": "".join(str(r[0]) for r in rows),
        "choices": "".join(str(r[1]) for r in rows),
    }


def sign_test(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n)


def experiment():
    train = list(solver.fresh())
    ref = json.loads((solver.HERE / "pruning.json").read_text())
    features, times = list(map(observe, train)), measure(train)
    assert digest(train) == ref["input_sha256"]
    for i, arm in enumerate(ARMS):
        assert (
            "".join(str(int(v[i] <= LIMIT)) for v in times)
            == ref["inclusive"][arm]["labels"]
        )
    fits = {}
    for fee in PRICE:
        fits[fee] = {
            label: fit(features, times, price, d, fixed)
            for label, price, d, fixed in (
                ("constant", fee, 0, False),
                ("one", fee, 1, False),
                ("fixed_set", fee, 3, True),
                ("adaptive", fee, 3, False),
                ("price_blind", 0, 3, False),
            )
        }
    result = {"arms": ARMS, "policies": fits}
    for split, specs in [("train", train), *generate(train)]:
        x = list(map(observe, specs))
        y = times if split == "train" else measure(specs)
        entry = result[split] = {
            "n": len(x),
            "input_sha256": digest(specs),
            "times": y,
            "union": sum(min(row) <= LIMIT for row in y),
            "comparisons": {},
        }
        for price, policies in fits.items():
            runs = {a: score(specs, y, t, price) for a, (_, _, t) in policies.items()}
            bounds = {
                "constant": fit(x, y, price, 0)[0],
                "adaptive": fit(x, y, price, 3)[0],
                "fixed_set": fit(x, y, price, 3, True)[0],
            }
            table = {a: compare(rows, runs["constant"]) for a, rows in runs.items()}
            assert (
                bounds["constant"]
                <= bounds["fixed_set"]
                <= bounds["adaptive"]
                <= entry["union"]
            )
            assert all(v["solved"] <= bounds["adaptive"] for v in table.values())
            if split == "train":
                for a, v in table.items():
                    if a != "price_blind":
                        assert (v["solved"], v["questions"]) == policies[a][:2]
            entry["comparisons"][price] = {"fitted": table, "hindsight": bounds}
            if split == "test" and price == 1:
                a = table["adaptive"]
                result["primary_p"] = sign_test(a["wins"], a["losses"])
    return result
