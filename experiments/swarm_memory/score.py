"""Offline evaluation; never used by the search policy."""

import json

from .hidden import TESTS
from .run import (
    ARMS,
    FAMILIES,
    ROOT,
    checked,
    engine,
    fingerprint,
    inspect,
    integration,
)


def score():
    assert inspect()["status"] == "verified"
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, value in manifest["files"].items():
        assert fingerprint((ROOT.parents[1] / name).read_text()) == value
    rows = json.loads((ROOT / "selection.json").read_text())
    calls = {
        file.stem: json.loads(file.read_bytes())
        for file in (ROOT / "calls").glob("*.json")
    }
    assert set(calls) == {k for r in rows for k in r["calls"]}
    assert len(rows) == 39 and len(calls) <= 156
    cells = []
    for r in rows:
        src = r["source"]
        family, name = r["family"], r["task"]
        assert len(r["calls"]) <= 4 and len(r["rounds"]) <= 4
        if src:
            assert all(checked(src, p) for p in FAMILIES[family].probes)
            assert integration(src, FAMILIES[family].tasks[name][1])
        valid = None
        if r["arm"] != "calibration":
            u, t = TESTS[family]
            valid = int(bool(src) and checked(src, u) and integration(src, t[name]))
        hints = [t["hint"] for t in r["turns"] if t["hint"]]
        records = [calls[key] for key in r["calls"]]
        cells.append(
            {
                "family": family,
                "task": name,
                "arm": r["arm"],
                "public": int(bool(src)),
                "strict": valid,
                "veto": r["veto"],
                "calls": len(records),
                "negative": sum(bool(h["avoid"]) for h in hints),
                "reuse": sum(bool(h["artifact"]) for h in hints),
                "errors": sum(bool(c["error"]) for c in records),
                "tokens": sum(c["usage"]["tokens"] for c in records),
                "usd": round(sum(c["usage"]["cost"] for c in records), 8),
            }
        )
    summary = {}
    for arm in (*ARMS, "calibration"):
        rows = [c for c in cells if c["arm"] == arm]
        stats = {
            k: round(sum(c[k] or 0 for c in rows), 8)
            for k in (
                "public",
                "strict",
                "calls",
                "tokens",
                "usd",
                "negative",
                "veto",
                "reuse",
                "errors",
            )
        }
        if arm == "calibration":
            del stats["strict"]
        stats["passed"] = [c["task"] for c in rows if c["strict"]]
        summary[arm] = stats
    report = {
        "summary": summary,
        "cells": cells,
        "physical": {
            "calls": len(calls),
            "tokens": sum(c["usage"]["tokens"] for c in calls.values()),
            "usd": round(sum(c["usage"]["cost"] for c in calls.values()), 8),
        },
    }
    engine.freeze(ROOT / "report.json", report)
    print(summary, report["physical"])


if __name__ == "__main__":
    score()
