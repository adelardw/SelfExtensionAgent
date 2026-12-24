"""Audit the archived pilot. Only metadata and snapshots are archived, not candidate code."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from .paired import digest
from .projects import MODELS, PROJECTS

ROOT = Path(__file__).parent


def read(name):
    return [
        json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()
    ]


def summarize():
    checkpoints = {}
    result = {}
    for name in ("baseline", "paired", "focused", "lines"):
        raw = read(name)
        rows = [r for r in raw if "accepted" in r]
        field = "arm" if name == "baseline" else "assignment"
        arms = "ABCD" if field == "arm" else ["hold", "send"]
        assert Counter((r["model"], r["case"], r[field]) for r in rows) == Counter(
            product(MODELS, PROJECTS, arms)
        )
        if field == "assignment":
            for entry in raw:
                key = entry["model"], entry["case"]
                if "snapshot" in entry:
                    snapshot = entry["snapshot"]
                    assert digest(snapshot) == entry["prefix"]
                    assert (
                        snapshot["model"] == entry["model"]
                        and snapshot["budget"]["accounted"] == 0
                    )
                    assert (
                        snapshot["budget"]["remaining"] == 48000
                        and snapshot["remaining_seconds"] == 90
                    )
                    assert (
                        snapshot["history"][-1] == "failed-check"
                        and not snapshot["revision"]
                    )
                    assert (
                        checkpoints.setdefault(key, entry["prefix"]) == entry["prefix"]
                    )
                else:
                    assert checkpoints[key] == entry["prefix"]
                    if entry["assignment"] == "send":
                        assert entry["agents"] >= 1
        for row in rows:
            budget = row["budget"]
            assert (
                budget["call_limit"] == 9
                and budget["main_floor"] == 4
                and budget["limit"] == 48000
            )
            assert not budget["reserved"] and budget["accounted"] <= budget["limit"]
            assert row["calls"] <= 9 and row["cost"] <= 0.008
            assert row["accepted"] == (
                row["stop"] == "complete"
                and row["grades"] == [0, 0]
                and not row["failed_requests"]
            )
        result[name] = {
            "runs": len(rows),
            "calls": sum(r["calls"] for r in rows),
            "tokens": sum(r["tokens"] for r in rows),
            "cost": round(sum(r["cost"] for r in rows), 8),
            "with_agents": sum(r["agents"] > 0 for r in rows),
            "with_joint_plan": sum(r["plans"] > 0 for r in rows),
            "returned_edges": sum(r["edges"] for r in rows),
            "with_applied_edit": sum("edit" in r["actions"] for r in rows)
            if field == "assignment"
            else None,
            "with_report_in_edit": sum(
                any(w.get("reports") for w in r["windows"]) for r in rows
            )
            if name in ("focused", "lines")
            else None,
            "public": sum(r["grades"][0] == 0 for r in rows),
            "hidden": sum(r["grades"][1] == 0 for r in rows),
            "accepted": sum(r["accepted"] for r in rows),
            "stops": dict(Counter(r["stop"] for r in rows)),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
