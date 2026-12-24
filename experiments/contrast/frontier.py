"""Minimum exact certificate size, using audit labels for lower bounds only."""

import json
from collections import Counter

if __package__:
    from .report import read, require
else:
    from report import read, require


def minimum(rows, truth):
    # With no unrestricted row still unseen, an all-negative conclusion
    # requires a set cover of rows by observed mismatching columns.
    if not truth or any(row is not None and len(row) != len(truth) for row in rows):
        raise ValueError("invalid panel")
    for i, r in enumerate(rows):
        if r == truth:
            return i + 1, len(truth), True
    target = sum(1 << i for i, row in enumerate(rows) if row is not None)
    cost = {0: 0}
    for j, value in enumerate(truth):
        rejected = sum(
            1 << i for i, row in enumerate(rows) if row is not None and row[j] != value
        )
        for mask, n in list(cost.items()):
            cost[mask | rejected] = min(cost.get(mask | rejected, n + 1), n + 1)
    return len(rows), cost[target], False


def frontier(root):
    d = read(root + "grades.json")
    modes = read("cascade.json")["replication" if root else "initial"]
    stats = Counter()
    for task in d.values():
        for b in task["banks"].values():
            rows = b["classes"]
            calls, labels, hit = minimum(rows[:-1], rows[-1])
            stats["min_calls"] += calls
            stats["min_labels"] += labels
            stats["positive" if hit else "negative"] += 1
            if hit:
                stats["mandatory_positive_labels"] += labels
            else:
                stats[f"cover_{labels}"] += 1
    for name, r in modes.items():
        require(
            r["calls"] >= stats["min_calls"] and r["labels"] >= stats["min_labels"],
            "below certificate",
        )
        stats[name + "_excess_calls"] = r["calls"] - stats["min_calls"]
        stats[name + "_excess_labels"] = r["labels"] - stats["min_labels"]
    require(not stats["serial_excess_calls"], "serial waste")
    return stats


if __name__ == "__main__":
    print(
        json.dumps(
            {"initial": frontier(""), "replication": frontier("replication/")},
            sort_keys=True,
            indent=2,
        )
    )
