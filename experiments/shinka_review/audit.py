"""Measure selection feedback in saved traces. No inference or candidate execution."""

import json
from collections import Counter

from experiments.diverse_swarm import run as d
from experiments.repair_compact import report as archived


def signals(runs):
    deltas = Counter()
    symptoms = Counter()
    per_run = Counter()
    for row in runs:
        n = 0
        for event in row["events"]:
            if event["kind"] == "repair-delta":
                deltas[event["outcome"]] += 1
                n += 1
            if event["kind"] == "repair-symptom":
                domain = row["domain"]
                symptoms[domain, "events"] += 1
                if event["failed_cases"] is not None:
                    symptoms[domain, "count_available"] += 1
        per_run[str(n)] += 1
    return {
        "runs": sum(per_run.values()),
        "runs_by_number_of_deltas": dict(per_run),
        "deltas": dict(deltas),
        "partial_gains": deltas["more_checks"] + deltas["fewer_failures"],
        "symptoms": {
            domain: {key: symptoms[domain, key] for key in ("events", "count_available")}
            for domain in {d for d, _ in symptoms}
        },
    }


def audit():
    grouped = {"previous": [], "recursive": []}
    by_series = {}
    for trial, inventory in (
        (archived.pilot, archived.compact_version),
        (archived.holdout, archived.repair_holdout_version),
        (archived.defaults, archived.repair_default_version),
    ):
        with trial.inputs(), d.study():
            archived.block(inventory)  # Check schedules, budgets and artifact hashes.
            block = {}
            for arm, runs in grouped.items():
                rows = [
                    json.loads(path.read_text())
                    for path in sorted(trial.DATA.glob(f"*-{arm}.json"))
                ]
                block[arm] = signals(rows)
                runs.extend(rows)
            by_series[trial.DATA.parent.name] = block
    return {
        "by_series": by_series,
        "instrumentation_totals": {k: signals(v) for k, v in grouped.items()},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
