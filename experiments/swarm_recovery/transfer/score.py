import json

from .hidden import EXTRA
from .run import ROOT, TASKS, Case, fingerprint, inspect, pilot


def score():
    assert inspect()["status"] == "verified"
    rows = json.loads((ROOT / "selection.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["files"]["hidden.py"] == fingerprint(
        (ROOT / "hidden.py").read_text()
    )
    assert len(rows) == 12
    calls = {
        file.stem: json.loads(file.read_bytes())
        for file in (ROOT / "calls").glob("*.json")
    }
    assert set(calls) == {k for r in rows for _, k in r["calls"]}
    cells = []
    for row in rows:
        k = row["case"]
        assert len(row["checks"]) <= 3 and len(row["calls"]) <= 2
        t = TASKS[k]
        goal = Case(t.family, t.task, "\n".join(t.public))
        public = bool(row["source"])
        if public:
            assert pilot.check(goal, row["source"])
        # Enforce the one-call interface on additional representative inputs.
        probe = """import answer
seen=[]
original=answer.unit
def observe(rows):
    seen.append(True)
    return original(rows)
answer.unit=observe
"""
        serial = (
            probe
            + "\n"
            + EXTRA[k]
            + "\nassert len(seen)=="
            + str(EXTRA[k].count("total("))
        )
        strict = public and pilot.check(goal, row["source"], serial)
        cells.append(
            {
                "case": k,
                "reuse": row["reuse"],
                "admitted": row["admitted"],
                "public": int(public),
                "strict": int(strict),
                "calls": len(row["calls"]),
                "checks": len(row["checks"]),
                "tokens": sum(calls[h]["usage"]["tokens"] for _, h in row["calls"]),
                "usd": round(
                    sum(calls[h]["usage"]["cost"] for _, h in row["calls"]), 8
                ),
            }
        )
    report = {
        "cells": cells,
        "physical": {
            "calls": len(calls),
            "tokens": sum(r["usage"]["tokens"] for r in calls.values()),
            "errors": sum(bool(r["error"]) for r in calls.values()),
            "usd": round(sum(r["usage"]["cost"] for r in calls.values()), 8),
        },
    }
    for mode in (False, True):
        cohort = [c for c in cells if c["reuse"] == mode]
        report["reuse" if mode else "cold"] = {
            k: round(sum(c[k] for c in cohort), 8)
            for k in (
                "calls",
                "tokens",
                "usd",
                "strict",
                "public",
                "checks",
                "admitted",
            )
        }
    pilot.freeze(ROOT / "report.json", report)
    print(report)


if __name__ == "__main__":
    score()
