"""Descriptive bounds for missing calls and the two-round variation, outside the testing family."""

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_fork.report import ARMS, MODELS, rows


def affected(v):
    return int(bool(v["interrupted"] or v["failed_requests"]))


def risk_bounds(data, left, right):
    """Allow each affected run to be 0 or 1. Hold other outcomes fixed."""
    sums = defaultdict(list)
    for (k, m, a, r), v in data.items():
        if a != left:
            continue
        w = data[k, m, right, r]
        lo = (0 if affected(v) else v["strict"]) - (1 if affected(w) else w["strict"])
        hi = (1 if affected(v) else v["strict"]) - (0 if affected(w) else w["strict"])
        delta = v["strict"] - w["strict"]
        sums[k].append((lo, delta, hi))
    return [
        round(
            100
            * sum(sum(x[i] for x in block) / len(block) for block in sums.values())
            / len(sums),
            6,
        )
        for i in range(3)
    ]


def repeat(data, arm, m=None):
    matched = [
        (v, data[k, model, a, "2"])
        for (k, model, a, r), v in data.items()
        if a == arm and r == "1" and (m is None or m == model)
    ]
    return {
        "states": len(matched),
        "both": sum(x["strict"] and y["strict"] for x, y in matched),
        "first_only": sum(x["strict"] and not y["strict"] for x, y in matched),
        "second_only": sum(y["strict"] and not x["strict"] for x, y in matched),
        "neither": sum(not (x["strict"] or y["strict"]) for x, y in matched),
        "affected": sum(affected(x) or affected(y) for x, y in matched),
    }


def overlap(data):
    """Descriptive coverage only. No credit for an oracle choosing between six runs."""
    complete = []
    for k, m, a, r in sorted(data):
        if a != "A" or any(data[k, m, b, r]["interrupted"] for b in ARMS):
            continue
        hits = [b for b in ARMS if data[k, m, b, r]["strict"]]
        complete.append((k, m, r, hits))
    return {
        "complete": len(complete),
        "hits": {a: sum(a in hits for _, _, _, hits in complete) for a in ARMS},
        "exclusive": {
            a: [[k, m, r] for k, m, r, hits in complete if hits == [a]] for a in ARMS
        },
    }


def build():
    _, data = rows()
    return {
        "overlap": overlap(data),
        "transport_bounds_pp": {
            pair: risk_bounds(data, *pair) for pair in ("FA", "CB", "DC", "ED", "FE")
        },
        "repeat": {
            m or "all": {a: repeat(data, a, m) for a in ARMS} for m in (None, *MODELS)
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2))
