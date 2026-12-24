"""Leave one historical task group out. A replay of previews, not live performance."""

import json
from statistics import mean

from .train import FAMILIES, ROLES, ROOT, credit, evolve, samples, utility


def encode(plan):
    names = tuple(k for w in plan for k in w)
    cuts = 0
    pos = 0
    for w in plan[:-1]:
        pos += len(w)
        cuts |= 1 << (pos - 1)
    return names + tuple(k for k in ROLES if k not in names), cuts, len(names)


def assess(plan, row):
    workers = size = rounds = 0
    for w in plan:
        rounds += 1
        workers += len(w)
        size += sum(row["bytes"][k] for k in w)
        if set(w).intersection(row["hits"]):
            break
    return {
        "workers": workers,
        "context_bytes": size,
        "rounds": rounds,
        "hit": int(bool(set(row["hits"]).intersection(k for w in plan for k in w))),
        "utility": utility(encode(plan), row),
    }


def average(metrics):
    return {k: mean(m[k] for m in metrics) for k in metrics[0]}


def cross_validate(rows):
    folds = []
    for i, family in enumerate(FAMILIES):
        subset = [r for r in rows if r["family"] == family]
        for group in sorted({r["group"] for r in subset}):
            train = [r for r in subset if r["group"] != group]
            test = [r for r in subset if r["group"] == group]
            if not train:
                raise ValueError("Need at least two groups per family")
            order = sorted(
                ROLES, key=lambda k: -mean(credit(r["hits"])[k] for r in train)
            )
            policy, details = evolve(train, seed=416 + i)
            plans = {
                "no_workers": [],
                "repair": [["repair"]],
                "full": [list(ROLES)],
                "shapley_serial": [[k] for k in order],
                "evolved": policy,
            }
            folds.append(
                {
                    "family": family,
                    "group": list(group),
                    "n": len(test),
                    "policies": plans,
                    "fit_gap": details["grid_max"] - details["evolved_score"],
                    "results": {
                        k: average([assess(p, r) for r in test])
                        for k, p in plans.items()
                    },
                }
            )
    if len({tuple(f["group"]) for f in folds}) != len(folds):
        raise ValueError("Group overlaps families")
    return {
        "means": {
            key: average([f["results"][key] for f in folds])
            for key in folds[0]["results"]
        },
        "folds": folds,
    }


if __name__ == "__main__":
    report = cross_validate(list(samples()))
    out = ROOT / "replay.json"
    if out.exists():
        if json.loads(out.read_bytes()) != report:
            raise ValueError("Replay has changed")
    else:
        with out.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    for policy, scores in report["means"].items():
        print(policy, {k: round(v, 4) for k, v in scores.items()})
