"""First-success policies using one bit of feedback after a mandatory root failure."""

import argparse
import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def score(rows, route):
    # Rows are (observed flag, full backup success mask, multiplicity).
    return sum(n for signal, mask, n in rows if mask & (1 << route[signal]))


def fit(rows, choices):
    """Single fixed backup and the same fit stratified by one observed bit."""

    def best(data, default):
        return min(choices, key=lambda j: (-score(data, (j, j)), j != default, j))

    base = best(rows, None)
    return (base, base), tuple(
        best([r for r in rows if r[0] == s], base) for s in (0, 1)
    )


def ceilings(rows, choices):
    fixed, observed = fit(rows, choices)
    two = max(
        sum(n for _, mask, n in rows if mask & ((1 << i) | (1 << j)))
        for i, j in combinations(choices, 2)
    )
    bounds = [
        score(rows, fixed),
        score(rows, observed),
        two,
        sum(n for _, mask, n in rows if mask),
    ]
    if bounds != sorted(bounds):
        raise ValueError("Invalid information hierarchy")
    return dict(
        zip(
            ("best_fixed", "best_signal", "best_oracle_bit", "any"), bounds, strict=True
        )
    )


def external(data, root):
    groups = data["groups"]
    if len(groups) < 2:
        raise ValueError("Need distinct projects")
    choices = [i for i in range(len(data["names"])) if i != root]
    failed = {
        k: [
            (int(bool(flags & (1 << root))), mask, n)
            for mask, flags, n in records
            if not mask & (1 << root)
        ]
        for k, records in groups.items()
    }
    all_rows = [row for rows in failed.values() for row in rows]
    total = sum(n for g in groups.values() for _, _, n in g)
    misses = sum(n for _, _, n in all_rows)
    folds = {}
    for project, test in sorted(failed.items()):
        train = [row for key, rows in failed.items() if key != project for row in rows]
        fixed, lookup = fit(train, choices)
        wins = losses = 0
        for bit, mask, n in test:
            # The choice is fixed before the simulator checks the selected outcome.
            a, b = fixed[bit], lookup[bit]
            diff = ((mask >> b) & 1) - ((mask >> a) & 1)
            wins += n * (diff > 0)
            losses += n * (diff < 0)
        folds[project] = {
            "fixed": score(test, fixed),
            "lookup": score(test, lookup),
            "wins": wins,
            "losses": losses,
            "base": fixed[0],
            "table": list(lookup),
        }
    counts = {
        k: sum(f[k] for f in folds.values())
        for k in ("fixed", "lookup", "wins", "losses")
    }
    return {
        "first": data["names"][root],
        "tasks": total,
        "first_pass": total - misses,
        "flagged_failures": sum(n for b, _, n in all_rows if b),
        "calls": total + misses,
        "folds": folds,
        **counts,
        "ceiling": ceilings(all_rows, choices),
    }


def pilot(data):
    def failed(which):
        return [
            (
                int(root[0] == "shape"),
                sum((v[0] == "pass") << i for i, v in enumerate(answers)),
                1,
            )
            for root, *answers in data[which]
            if root[0] != "pass"
        ]

    def deploy(route):
        solved = calls = tokens = units = 0
        for root, *answers in data["test"]:
            if root[0] == "pass":
                attempts = [root]
            else:
                bit = int(root[0] == "shape")
                attempts = [root, answers[route[bit]]]
            solved += attempts[-1][0] == "pass"
            calls += len(attempts)
            tokens += sum(v[1] for v in attempts)
            units += sum(v[2] for v in attempts)
        return {
            "choice": [names[j] for j in route],
            "solved": solved,
            "calls": calls,
            "tokens": tokens,
            "usd": f"{units // 10**10}.{units % 10**10:010d}",
        }

    names = data["names"]
    choices = range(len(names))
    fixed, lookup = fit(failed("dev"), choices)
    posthoc = names.index("repeat1"), names.index("construct")
    return {
        "fixed": {name: deploy((i, i)) for i, name in enumerate(names)},
        "dev_fixed": deploy(fixed),
        "dev_lookup": deploy(lookup),
        "posthoc": deploy(posthoc),
        "ceiling": ceilings(failed("test"), choices),
        "first_pass": len(data["test"]) - len(failed("test")),
    }


def evaluate(data):
    return {
        "pilot": pilot(data["pilot"]),
        "external": {
            label: [external(g, j) for j in range(len(g["names"]))]
            for label, g in data["external"].items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = evaluate(json.loads((HERE / "inputs.json").read_text()))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    target = HERE / "results.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Results mismatch")
    print(output["pilot"])
    for k, cohort in output["external"].items():
        for i, r in enumerate(cohort):
            print(
                k,
                i,
                *[
                    r[f]
                    for f in (
                        "first_pass",
                        "flagged_failures",
                        "fixed",
                        "lookup",
                        "wins",
                        "losses",
                    )
                ],
                r["ceiling"],
            )
