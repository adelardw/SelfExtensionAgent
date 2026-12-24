"""Audit matched forks and the two independent exit codes from the archive."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from experiments.seven.projects import MODELS, PROJECTS
from experiments.seven.transfer import CASES

ROOT = Path(__file__).parent


def summarize():
    summary = {}
    prefixes = {}
    for trial, cases in (
        ("compact", PROJECTS),
        ("retry", PROJECTS),
        ("repair", PROJECTS),
        ("transfer", CASES),
    ):
        rows = [
            json.loads(line)
            for line in (ROOT / f"{trial}.jsonl").read_text().splitlines()
        ]
        by_key = {(r["model"], r["case"], r["assignment"]): r for r in rows}
        assert len(rows) == len(by_key)
        assert set(by_key) == set(product(MODELS, cases, ("hold", "send")))
        for row in rows:
            budget = row["budget"]
            key = row["model"], row["case"]
            assert prefixes.setdefault(key, row["prefix"]) == row["prefix"]
            assert budget["limit"] == 48000 and budget["call_limit"] == 9
            assert 0 < row["calls"] <= 9 and 0 < row["tokens"] <= 48000
            assert budget["main_calls"] + budget["auxiliary_calls"] <= 9
            assert budget["accounted"] <= 48000 and not budget["reserved"]
            assert max(row["cost"], budget["spent_usd"]) <= 0.008
            assert row["accepted"] == (
                row["stop"] == "complete"
                and "check" in row["actions"]
                and row["grades"] == [0, 0]
                and not row["failed_requests"]
            )
        summary[trial] = {
            "runs": len(rows),
            "accepted": sum(row["accepted"] for row in rows),
            "accepted_by_assignment": {
                a: sum(r["accepted"] for r in rows if r["assignment"] == a)
                for a in ("hold", "send")
            },
            "accepted_by_model": {
                m: sum(r["accepted"] for r in rows if r["model"] == m) for m in MODELS
            },
            "false_completion": sum(
                r["stop"] == "complete" and r["grades"] != [0, 0] for r in rows
            ),
            "stops": dict(Counter(r["stop"] for r in rows)),
            "calls": sum(r["calls"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "cost_usd": round(sum(r["cost"] for r in rows), 8),
        }
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
