"""Descriptive task-resampling intervals. Both model observations move together."""

import json
import random
from collections import defaultdict
from fractions import Fraction

if __package__:
    from .report import read
else:
    from report import read


def summarize(path, seed, draws=20000):
    by_task = defaultdict(list)
    for name, row in read(path + "report.json")["per_bank"].items():
        by_task[name.rsplit("-", 1)[0]].append(row)
    result = {}
    for key in ["uniform", "first_probe"]:
        diffs = [
            sum(Fraction(r["active"]) - Fraction(r[key]) for r in rows) / 2
            for rows in by_task.values()
        ]
        rng = random.Random(seed)
        weights = [float(x) * 100 / len(diffs) for x in diffs]
        samples = sorted(
            sum(rng.choices(weights, k=len(weights))) for _ in range(draws)
        )
        result[key] = {
            "mean_pp": round(sum(weights), 6),
            "percentile_95_pp": [
                round(samples[int(draws * p)], 6) for p in (0.025, 0.975)
            ],
            "positive": sum(x > 0 for x in diffs),
            "negative": sum(x < 0 for x in diffs),
            "zero": diffs.count(0),
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "initial": summarize("", 42013),
                "replication": summarize("replication/", 42014),
            },
            indent=2,
            sort_keys=True,
        )
    )
