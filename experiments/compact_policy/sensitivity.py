"""Descriptive stress test. Same permutations within each queue for both arms and models."""

import json
from itertools import permutations

from experiments.field_trial.analysis import sign_test

from . import queue, run


def sensitivity(rows, tasks, cap):
    index = {(r["case"], r["model"], r["arm"]): r for r in rows}
    margins, ranges = [], []
    for i in range(0, len(tasks), 4):
        values = []
        for order in permutations(tasks[i : i + 4]):
            delta = 0
            for model in run.MODELS:
                for arm in run.ARMS:
                    group = [index[k, model, arm] for k in order]
                    delta += (1 if arm == "direct" else -1) * sum(
                        r["solved"] for r in queue.prefix(group, cap)
                    )
            values.append(delta)
        ranges.append([min(values), max(values)])
        margins.append(sum(values))
    return {
        "range_all_orders": [
            sum(low for low, _ in ranges),
            sum(high for _, high in ranges),
        ],
        "mean_delta": sum(margins) / 24,
        "queue_ranges": ranges,
        "p_by_queue_mean": sign_test(margins),
    }


def main():
    report = run.load(queue.ROOT / "report.json")
    tasks = list(queue.frozen()["tasks"])
    rows = report["rows"]
    for row in rows:
        job = [row["block"], row["case"], run.MODELS.index(row["model"]), row["arm"]]
        raw = run.load(queue.OUTPUT / run.path(job).name)
        if run.fingerprint(raw) != row["hash"] or raw["usage"]["cost"] != row["cost"]:
            raise ValueError("trial log drift")
    out = {}
    for cap in queue.CAPS:
        if queue.throughput(rows, tasks, cap) != report["throughput"][str(cap)]:
            raise ValueError("queue results drift")
        out[cap] = sensitivity(rows, tasks, cap)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
