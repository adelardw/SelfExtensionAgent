"""Fresh, budget-matched continue-or-restart diagnostic. No live generation."""

import argparse
import json
import random
import sys
from collections import Counter
from itertools import islice
from math import comb
from pathlib import Path

if __package__:
    from .prepare import PILOT, pinned
else:
    from prepare import PILOT, pinned

HERE = Path(__file__).resolve().parent
OLD = pinned(
    PILOT / "packing_results.json",
    "e5a67b5be15068a58e63c579a5edf345851623adc065383395e53867217336dd",
)
SOURCE = pinned(
    HERE.parents[1] / "src/coding/probe_search.py",
    "29f6aaec039f746fccfbb6fe618278ee112dca910f43a0a15891125acaf9770d",
)
sys.path.insert(0, str(SOURCE.parent))
from probe_search import packing_prefixes

TOTAL = 128
TIMES = (32, 16, 64)


def tasks():
    def signature(spec):
        return spec["capacity"], tuple(sorted(spec["weights"]))

    used = {
        signature(t["spec"])
        for section in json.loads(OLD.read_text()).values()
        for t in section["inputs"]
    }
    for split, size in (("dev", 400), ("test", 1200)):
        for i in range(size):
            rng = random.Random("timing-1/" + split + "/" + str(i))
            bins, capacity = 4 + i % 4, 21 + i % 11
            while True:
                w = []
                for _ in range(bins):
                    a, b = sorted(rng.sample(range(1, capacity), 2))
                    w.extend([a, b - a, capacity - b])
                rng.shuffle(w)
                spec = {"capacity": capacity, "weights": w, "bins": bins}
                if signature(spec) not in used:
                    used.add(signature(spec))
                    yield split, spec
                    break


def stream(spec, descending):
    counters = {}
    return packing_prefixes(
        **spec, descending=descending, symmetry=True, counters=counters
    ), counters


def consume(spec, gen, limit):
    i = 0
    for i, ans in enumerate(islice(gen, limit), 1):
        if ans is None:
            continue
        loads = [0] * spec["bins"]
        for q, w in zip(ans, spec["weights"], strict=True):
            if type(q) is not int or not 0 <= q < spec["bins"]:
                raise ValueError("Invalid bin")
            loads[q] += w
        if not all(v == spec["capacity"] for v in loads):
            raise ValueError("Invalid fill")
        return 1, i
    return 0, i


def trace(spec, t):
    iterator, counters = stream(spec, True)
    early, spent = consume(spec, iterator, t)
    if counters["scanned"] - counters["skipped"] != spent:
        raise ValueError("Early exhaustion")
    scanned = counters["scanned"]
    skips = counters["skipped"]
    choices = []
    for restart in (False, True):
        if early:
            choices.append((1, spent, scanned))
            continue
        gen, count = stream(spec, False) if restart else (iterator, counters)
        ok, n = consume(spec, gen, TOTAL - t)
        if count["scanned"] - count["skipped"] != n + (0 if restart else t):
            raise ValueError("Budget drift or exhausted stream")
        choices.append((ok, spent + n, count["scanned"] + (scanned if restart else 0)))
    return spec["bins"], skips, early, choices


def fit(rows):
    # Positive difference favors restarting at the checkpoint.
    deltas = Counter()
    for _, skips, early, out in rows:
        if not early:
            deltas[skips] += out[1][0] - out[0][0]
    net = sum(deltas.values())
    base = int(net > 0)
    best = max(0, net)
    rule = (None, base, base)
    low = 0
    for left, cut in zip(sorted(deltas), sorted(deltas)[1:]):
        low += deltas[left]
        high = net - low
        score = max(0, low) + max(0, high)
        if score > best:
            best = score
            rule = (
                cut,
                base if low == 0 else int(low > 0),
                base if high == 0 else int(high > 0),
            )
    return base, rule


def exact(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n)


def evaluate(train, test):
    base, (cut, lo, hi) = fit(train)
    size = {s: fit([r for r in train if r[0] == s])[0] for s in range(4, 8)}

    def summarize(rows):
        totals = {
            name: Counter() for name in ("fixed", "bit", "size", "continue", "restart")
        }
        pair = Counter(wins=0, losses=0, missed=0, unreachable=0, early=0, union=0)
        for bins, skips, early, choices in rows:
            route = hi if cut is not None and skips >= cut else lo
            for name, j in (
                ("fixed", base),
                ("bit", route),
                ("size", size[bins]),
                ("continue", 0),
                ("restart", 1),
            ):
                ok, probes, scanned = choices[j]
                totals[name].update(
                    solved=ok,
                    probes=probes,
                    scanned=scanned,
                    restarts=int(not early and j),
                )
            a, b = choices[base][0], choices[route][0]
            union = max(action[0] for action in choices)
            pair.update(
                wins=int(b > a),
                losses=int(b < a),
                missed=union - b,
                unreachable=1 - union,
                early=early,
                union=union,
            )
        return {
            "tasks": len(rows),
            "policies": totals,
            **pair,
            "p_two_sided": exact(pair["wins"], pair["losses"]),
        }

    return {
        "fixed": base,
        "rule": [cut, lo, hi],
        "sizes": {str(k): v for k, v in size.items()},
        "dev": summarize(train),
        "test": summarize(test),
        "by_size": {str(s): summarize([r for r in test if r[0] == s]) for s in size},
    }


def run():
    data = list(tasks())
    return {
        str(t): evaluate(
            *[
                [trace(spec, t) for tag, spec in data if tag == stage]
                for stage in ("dev", "test")
            ]
        )
        for t in TIMES
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = run()
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    target = HERE / "search.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Search replay mismatch")
    for t, r in output.items():
        print(t, r["fixed"], r["rule"], r["sizes"], r["test"])
