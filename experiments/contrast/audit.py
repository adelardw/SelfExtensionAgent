"""Post-hoc sensitivity to the promise that some row passes all probes.

Stop splitting when all remaining rows agree. A random audit of the
unchallenged columns can then reject the group but cannot change its order.
All expectations integrate over the audit order, with no Monte Carlo draws.
"""

import json
from collections import Counter
from fractions import Fraction
from math import comb

if __package__:
    from .report import read, require
    from .select_bank import choose
else:
    from report import read, require
    from select_bank import choose


def survival(n, misses, limit):
    """False acceptance after up to limit distinct labels, given misses > 0."""
    if not 0 <= misses <= n or limit < 0:
        raise ValueError("invalid audit parameters")
    k = min(n, limit)
    return Fraction(comb(n - misses, k), comb(n, k))


def audit_cost(n, misses, limit):
    """Expected additional labels with early rejection."""
    return sum((survival(n, misses, i) for i in range(min(limit, n))), Fraction())


def separate(rows, count, label):
    live = [i for i, row in enumerate(rows) if row is not None]
    todo = list(range(count))
    while live and todo:
        t, _, score = choose([[rows[i][j] for j in todo] for i in live])
        if not score[t]:
            break
        j = todo.pop(t)
        observed = label(j)
        live = [i for i in live if rows[i][j] == observed]
    return (live[0] if live else None), todo


def audit(root):
    stats = Counter()
    grid = {k: Counter() for k in (0, 1, 2, 4, 8, "all")}
    for task in read(root + "grades.json").values():
        for b in task["banks"].values():
            *rows, truth = b["classes"]
            chosen, todo = separate(rows, len(truth), truth.__getitem__)
            spent = len(truth) - len(todo)
            target = next((i for i, r in enumerate(rows) if r == truth), None)
            stats["splits"] += spent
            stats["banks"] += 1
            if target is not None:
                require(chosen == target, "lost a full match")
                stats["full_match"] += 1
                stats["strict"] += b["held_matches"][chosen]
                stats["hidden_failure"] += not b["held_matches"][chosen]
            elif chosen is None:
                stats["empty"] += 1
            else:
                stats["unanimous_wrong"] += 1
            for k, metrics in grid.items():
                metrics["labels"] += spent
                if chosen is None:
                    continue
                n = len(todo)
                misses = sum(rows[chosen][j] != truth[j] for j in todo)
                require((misses == 0) == (target is not None), "audit drift")
                cap = n if k == "all" else k
                metrics["labels"] += audit_cost(n, misses, cap)
                metrics["panel_errors"] += int(misses > 0) * survival(n, misses, cap)
    for metrics in grid.values():
        metrics["false"] = metrics["panel_errors"] + stats["hidden_failure"]
        metrics["abstain"] = stats["banks"] - metrics["false"] - stats["strict"]
    require(not grid["all"]["panel_errors"], "full audit drift")
    return {
        "summary": stats,
        "audit": {
            str(k): {name: round(float(x), 6) for name, x in row.items()}
            for k, row in grid.items()
        },
    }


def main():
    return {"initial": audit(""), "replication": audit("replication/")}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
