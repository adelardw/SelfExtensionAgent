"""Held-out grading after the complete public selection has been frozen."""

import json
from collections import Counter

from src.harness.recovery import fingerprint
from src.security.integrity import inspect

from .hidden import EXTRA
from .run import CALLS, CASES, ROOT, check, freeze


def grade():
    assert inspect()["status"] == "verified"
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["files"]["hidden.py"] == fingerprint(
        (ROOT / "hidden.py").read_text()
    )
    rows = json.loads((ROOT / "selection.json").read_text())
    assert len(rows) == 27
    calls = {file.stem: json.loads(file.read_bytes()) for file in CALLS.glob("*.json")}
    assert set(calls) == {k for r in rows for k in r["used"]}
    result = []
    for row in rows:
        name = row["case"]
        public = bool(row["source"])
        assert len(row["used"]) <= 6 and len(row["checks"]) <= 6
        if public:
            assert check(CASES[name], row["source"])
        passed = public and check(CASES[name], row["source"], EXTRA[name])
        records = [calls[key] for key in row["used"]]
        result.append(
            {
                "case": name,
                "arm": "calibration" if name in tuple(CASES)[:3] else row["arm"],
                "public": int(public),
                "strict": int(passed),
                "recalls": row["recalls"],
                "calls": len(records),
                "tokens": sum(r["usage"]["tokens"] for r in records),
                "usd": round(sum(r["usage"]["cost"] for r in records), 8),
                "errors": sum(bool(r["error"]) for r in records),
            }
        )
    summary = {}
    for arm in ("calibration", "solo", "fixed", "cold", "warm"):
        cells = [r for r in result if r["arm"] == arm]
        summary[arm] = {
            k: round(sum(r[k] for r in cells), 8)
            for k in ("public", "strict", "recalls", "calls", "tokens", "usd", "errors")
        }
        summary[arm]["passed"] = [r["case"] for r in cells if r["strict"]]
    report = {
        "summary": summary,
        "cells": result,
        "physical": {
            "calls": len(calls),
            "usd": round(sum(r["usage"]["cost"] for r in calls.values()), 8),
            "tokens": sum(r["usage"]["tokens"] for r in calls.values()),
            "errors": dict(Counter(r["error"] for r in calls.values() if r["error"])),
            "estimates": sum(
                bool(r["usage"]["cost_estimated"]) for r in calls.values()
            ),
        },
    }
    freeze(ROOT / "report.json", report)
    print(summary, report["physical"])


if __name__ == "__main__":
    grade()
