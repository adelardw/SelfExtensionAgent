"""Reconstruct the comparison from frozen assignments, retaining failures."""

import json
from unittest.mock import patch

from experiments.collective_runtime.audit import repair_ledger_version
from experiments.external_plus import report as old
from experiments.failure_feedback import report as previous

from . import run as t


def split(rows, cases):
    with patch.object(previous, "t", t):
        group = previous.split(rows, cases)
    for arm, result in group["arms"].items():
        subset = [r for r in rows if r["case"] in cases and r["arm"] == arm]
        result["full_test_pass"] = sum(r["artifact"] for r in subset)
        result["reads"] = sum(r["activity"].get("read", 0) for r in subset)
        result["undelivered"] = [
            [r["case"], r["model"], r["stop"]]
            for r in subset
            if r["artifact"] and not r["ok"]
        ]
    return group


def report():
    with patch.dict(old.VERSIONS, {t: repair_ledger_version}):
        rows = old.audit(t)
    return {
        "usage": old.summarize(rows)["usage"],
        "fresh": split(rows, t.NEW),
        "diagnostic": split(rows, t.KNOWN),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
