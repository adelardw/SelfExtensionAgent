"""Post hoc decomposition of strict delivery into availability and missed opportunities.

Counts per trajectory. Never relabel a failed submission. Offline replay only.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_repair.report import require


def ledger():
    for path in (
        HERE / "assignments.csv",
        HERE.parent / "contrast_fork/assignments.csv",
    ):
        with path.open(newline="") as src:
            for row in csv.DictReader(src):
                if row.get("study"):
                    yield (
                        row["study"],
                        row["arm"],
                        int(row["passed_file_seen"]),
                        int(row["strict"]),
                        0,
                    )
                else:
                    yield (
                        "I",
                        row["arm"],
                        int(row["any_good"]),
                        int(row["strict"]),
                        int(row["interrupted"]),
                    )


def decompose(records):
    counts = defaultdict(Counter)
    for study, arm, available, strict, lost in records:
        require(
            0 <= strict <= available <= 1 and 0 <= lost <= 1 - available,
            "inconsistent delivery",
        )
        for group in (f"{study}.{arm}", study, "all"):
            counts[group].update(
                n=1,
                available=available,
                strict=strict,
                missed=available - strict,
                none_seen=1 - available - lost,
                interrupted=lost,
            )
    return {k: dict(v) for k, v in counts.items()}


def paired():
    """Report each direction. Interrupted pairs have unknown archive contents."""
    policies = {
        "D": ("open", "single"),
        "F": ("relay", "single"),
        "G": ("relay", "single"),
        "H": ("relay", "single"),
        "I": ("F", "A"),
    }
    matched = defaultdict(dict)
    for path in (
        HERE / "assignments.csv",
        HERE.parent / "contrast_fork/assignments.csv",
    ):
        with path.open(newline="") as src:
            for v in csv.DictReader(src):
                study = v.get("study", "I")
                if v["arm"] not in policies[study]:
                    continue
                key = (
                    study,
                    v.get("problem", v.get("exercise")),
                    v["endpoint"],
                    v.get("round", "1"),
                )
                require(v["arm"] not in matched[key], "duplicate paired arm")
                matched[key][v["arm"]] = (
                    int(v["strict"]),
                    int(v.get("passed_file_seen", v.get("any_good"))),
                    int(v.get("interrupted", 0)),
                )
    counts = defaultdict(Counter)
    for (study, *_), pair in matched.items():
        first, second = policies[study]
        x, y = pair[first], pair[second]
        if x[2] or y[2]:
            counts[study]["unknown"] += 1
            continue
        counts[study].update(
            complete=1,
            team_only=x[0] * (1 - y[0]),
            owner_only=y[0] * (1 - x[0]),
            beyond_owner=x[0] * (1 - y[1]),
            beyond_team=y[0] * (1 - x[1]),
            both=x[0] * y[0],
            none=(1 - x[0]) * (1 - y[0]),
        )
    return {s: dict(x) for s, x in counts.items()}


def build():
    out = decompose(ledger())
    require(out["all"]["n"] == 2040, "missing assignments")
    out["pairs"] = paired()
    return out


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, indent=2))
