"""Recompute paired outcomes from redacted per-run measurements only."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from .projects import MODELS, PROJECTS
from .transfer import CASES

ROOT = Path(__file__).parent / "recheck"


def summarize():
    report = {}
    prefixes = {}
    for trial in ("trial", "raw", "complete", "transfer", "receipt", "repeat", "final"):
        cases = CASES if trial in ("transfer", "receipt", "repeat") else PROJECTS
        rows = [
            json.loads(line)
            for line in (ROOT / (trial + ".jsonl")).read_text().splitlines()
        ]
        assert Counter(
            (r["model"], r["case"], r["assignment"]) for r in rows
        ) == Counter(product(MODELS, cases, ("hold", "send")))
        pairs = Counter()
        for model, case in product(MODELS, cases):
            pair = [r for r in rows if (r["model"], r["case"]) == (model, case)]
            assert pair[0]["prefix"] == pair[1]["prefix"]
            hold, send = sorted(pair, key=lambda x: x["assignment"])
            pairs[
                {1: "send", 0: "tie", -1: "hold"}[
                    int(send["accepted"]) - int(hold["accepted"])
                ]
            ] += 1
            if trial in ("receipt", "repeat"):
                assert (
                    prefixes.setdefault((model, case), pair[0]["prefix"])
                    == pair[0]["prefix"]
                )
        for row in rows:
            budget = row["budget"]
            assert budget["limit"] == 48000 and budget["call_limit"] == 9
            assert budget["main_calls"] + budget["auxiliary_calls"] <= 9
            assert (
                row["calls"] <= 9
                and budget["accounted"] <= 48000
                and not budget["reserved"]
            )
            assert max(row["cost"], budget.get("spent_usd", 0)) <= 0.008
            assert row["accepted"] == bool(
                row["grades"] == [0, 0]
                and row["stop"] == "complete"
                and "check" in row["actions"]
                and not row["failed_requests"]
            )
        report[trial] = {
            "runs": len(rows),
            "pairs": {k: pairs[k] for k in ("send", "tie", "hold")},
            "tokens_by_assignment": {
                k: sum(r["tokens"] for r in rows if r["assignment"] == k)
                for k in ("send", "hold")
            },
            "accepted": sum(r["accepted"] for r in rows),
            "accepted_by_assignment": {
                arm: sum(r["accepted"] for r in rows if r["assignment"] == arm)
                for arm in ("send", "hold")
            },
            "both_tests_passed": sum(r["grades"] == [0, 0] for r in rows),
            "false_completion": sum(
                r["stop"] == "complete" and r["grades"] != [0, 0] for r in rows
            ),
            "with_report": sum(any(e["reports"] for e in r["repairs"]) for r in rows),
            "calls": sum(r["calls"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "cost_usd": round(sum(r["cost"] for r in rows), 8),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
