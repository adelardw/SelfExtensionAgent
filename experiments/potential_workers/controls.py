"""Exploratory paired comparisons on the sealed Study I data, without inference."""

import json

from experiments.contrast_fork.report import ARMS, compare, holm, rows


def compute():
    _, data = rows()
    comparisons = {"F" + a: compare(data, "F" + a) for a in ARMS if a != "F"}
    adjusted = holm({key: entry["p"] for key, entry in comparisons.items()})
    for key, entry in comparisons.items():
        entry["holm_five"] = adjusted[key]
    costs = {}
    for arm in ARMS:
        members = [r for (_, _, a, _), r in data.items() if arm == a]
        costs[arm] = {
            k: sum(r[k] for r in members)
            for k in ("strict", "tokens", "interrupted", "calls")
        }
    return {
        "scope": "post hoc, shared exercise blocks, no new model calls",
        "totals": costs,
        "differences": comparisons,
    }


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, sort_keys=True))
