"""One analysis block per problem, retaining both settings and both policies."""

import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.contrast_followup import report as g

HERE = Path(__file__).resolve().parent


def discordant(rows, cells):
    by = {}
    for flag in ("neither", "single", "relay", "both"):
        subset = [
            (k, m)
            for k, m in cells
            if ("neither", "single", "relay", "both")[
                rows[k, m, "single"]["truncated"] + 2 * rows[k, m, "relay"]["truncated"]
            ]
            == flag
        ]
        by[flag] = {
            "n": len(subset),
            "wins": sum(
                rows[k, m, "relay"]["strict"] > rows[k, m, "single"]["strict"]
                for k, m in subset
            ),
            "losses": sum(
                rows[k, m, "relay"]["strict"] < rows[k, m, "single"]["strict"]
                for k, m in subset
            ),
        }
    return by


def report():
    old, keys, low, _, _ = g.validated_rows(g.HERE, 938101, g.f.HERE, 1500)
    inputs, cells, high, grades, reserve = g.validated_rows(HERE, 274915, g.HERE, 3000)
    g.d.require(old == inputs and cells == keys, "unpaired")
    summary = g.summarize(inputs, cells, high, grades, reserve, 274915)
    summary["post_assignment_truncation"] = {
        "G": discordant(low, cells),
        "H": discordant(high, cells),
    }
    summary["sensitivity"] = {}
    for arm in ("relay", "single", "gap"):

        def metric(row, k, m, arm=arm):
            if arm != "gap":
                return row[k, m, arm]["strict"]
            return row[k, m, "relay"]["strict"] - row[k, m, "single"]["strict"]

        summary["sensitivity"][arm] = g.f.paired(
            [
                (g.f.family(k), k, metric(high, k, m) - metric(low, k, m))
                for k, m in cells
            ],
            274915,
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
