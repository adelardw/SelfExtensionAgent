"""Descriptive post-hoc CPU timing. No fitting, adaptive stopping or live inference."""

import json
from itertools import permutations
from statistics import median
from time import process_time_ns

from . import rescue
from .search import HERE


def measure():
    rescue.check_design()
    archive = json.loads((HERE / "rescue.json").read_text())
    tree = json.loads((HERE / "search.json").read_text())["tree"]
    names = ("resume", "fixed_bin", "expand")
    result = {}
    for cohort, rows in rescue.cohorts():
        stats = {method: [] for method in names}
        # Warm the interpreter on all three paths before measuring.
        for method in names:
            rescue.simulate(rows, method, tree)
        for order in permutations(names):
            for method in order:
                start = process_time_ns()
                trial = rescue.simulate(rows, method, tree)
                elapsed = process_time_ns() - start
                recorded = archive[cohort]["runs"][method]
                if (trial["labels"], trial["spent"]) != (
                    recorded["labels"],
                    recorded["spent"],
                ):
                    raise ValueError("Different timed run")
                stats[method].append(elapsed)
        result[cohort] = {
            key: {
                "ns": times,
                "median_ms": round(median(times) / 1e6, 3),
                "accepted_per_cpu_s": round(
                    archive[cohort]["runs"][key]["hits"] * 1e9 / median(times), 1
                ),
            }
            for key, times in stats.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(measure(), sort_keys=True, indent=2))
