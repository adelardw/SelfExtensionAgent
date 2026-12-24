"""Exact-fill search. Bare and verification-inclusive accounting on the same trace."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

if __package__:
    from . import search
else:
    import search

HERE = Path(__file__).resolve().parent
MODES = ("bare", "min", "changed", "all")


def fresh():
    def signature(spec):
        return spec["capacity"], tuple(sorted(spec["weights"]))

    used = {
        signature(t["spec"])
        for section in json.loads(search.OLD.read_text()).values()
        for t in section["inputs"]
    }
    used.update(signature(spec) for _, spec in search.tasks())
    for i in range(1200):
        rng = random.Random("certificate-1/test/" + str(i))
        bins, capacity = 4 + i % 4, 21 + i % 11
        while True:
            w = []
            for _ in range(bins):
                x, y = sorted(rng.sample(range(1, capacity), 2))
                w.extend([x, y - x, capacity - y])
            rng.shuffle(w)
            spec = {"capacity": capacity, "weights": w, "bins": bins}
            if signature(spec) not in used:
                used.add(signature(spec))
                yield spec
                break


def suffixes(items):
    values = [1]
    for w in reversed(items):
        values.append(values[-1] | (values[-1] << w))
    return values[::-1]


def steps(spec, mode):
    if mode not in MODES:
        raise ValueError("Invalid mode")
    weights = spec["weights"]
    bins, capacity = spec["bins"], spec["capacity"]
    if (
        len(weights) == 0
        or bins <= 0
        or capacity <= 0
        or any(type(w) is not int or w <= 0 for w in weights)
        or sum(weights) != bins * capacity
    ):
        raise ValueError("Only positive exact-fill tasks are supported")
    order = sorted(range(len(weights)), key=lambda i: -weights[i])
    remaining = [capacity] * bins
    answer = [-1] * len(weights)
    scanned = 0
    if mode in ("changed", "all"):
        sums = suffixes([weights[i] for i in order])
        for _ in order:
            yield "init", scanned, None

    def visit(depth):
        nonlocal scanned
        i = order[depth]
        w = weights[i]
        seen = set()
        for j, cap in enumerate(remaining):
            scanned += 1
            if cap in seen:
                continue
            seen.add(cap)
            if cap < w:
                yield "probe", scanned, None
                continue
            answer[i] = j
            remaining[j] -= w
            last = depth + 1 == len(order)
            # Charge the last successful prefix exactly once. An integral
            # exact fill leaves no unchecked residual at full depth.
            yield "probe", scanned, answer.copy() if last else None
            if not last:
                keep = True
                if mode == "min":
                    yield "check", scanned, None
                    keep = not (0 < remaining[j] < weights[order[-1]])
                elif mode != "bare":
                    for residual in remaining if mode == "all" else (remaining[j],):
                        yield "check", scanned, None
                        if not ((sums[depth + 1] >> residual) & 1):
                            keep = False
                            break
                if keep:
                    yield from visit(depth + 1)
            remaining[j] += w

    yield from visit(0)


def run_one(spec, mode, metered):
    counts = Counter(solved=0, probe=0, init=0, check=0, scanned=0)
    if mode == "bare":
        original, _ = search.stream(spec, True)
    budget = search.TOTAL
    for event, scanned, ans in steps(spec, mode):
        if mode == "bare" and next(original) != ans:
            raise ValueError("Different bare trace")
        counts["scanned"] = scanned
        counts[event] += 1
        if metered or event == "probe":
            budget -= 1
        if ans is not None:
            search.consume(spec, iter([ans]), 1)
            counts["solved"] = 1
            break
        if not budget:
            break
    return counts


def evaluate():
    data = list(fresh())
    result = {
        "input_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
        "tasks": len(data),
    }
    comparison = [search.trace(spec, 32)[3] for spec in data]
    result["restart"] = sum(b[0] for _, b in comparison)
    result["union"] = sum(max(a[0], b[0]) for a, b in comparison)
    for metered in (False, True):
        section = {}
        for mode in MODES:
            total = Counter()
            sizes = {str(k): Counter() for k in range(4, 8)}
            labels = []
            for spec, (a, b) in zip(data, comparison, strict=True):
                row = run_one(spec, mode, metered)
                solved = row["solved"]
                if mode == "bare" and (solved, row["probe"], row["scanned"]) != a:
                    raise ValueError("Control mismatch")
                union = max(a[0], b[0])
                row.update(
                    wins=int(solved > a[0]),
                    losses=int(solved < a[0]),
                    beyond=int(solved > union),
                    below=int(solved < union),
                )
                total.update(row)
                sizes[str(spec["bins"])].update(row)
                labels.append(str(solved))
            section[mode] = {"total": total, "sizes": sizes, "labels": "".join(labels)}
        result["inclusive" if metered else "prefix"] = section
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = evaluate()
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    target = HERE / "pruning.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Pruning replay mismatch")
    print(output["restart"], output["union"])
    for s in ("prefix", "inclusive"):
        for k, r in output[s].items():
            print(s, k, r["total"])
