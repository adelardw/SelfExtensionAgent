"""Audit unchanged outputs. Count network calls, including failed requests.

TrialModel logs the actor before budget admission, so check every difference.
"""

import asyncio
import json

from . import run


def receipt(path):
    row = json.loads(path.read_bytes())
    denied = [
        a
        for a, kind, status in row["problems"]
        if kind == "BudgetExceeded" and status is None
    ]
    count = row["usage"]["calls"] + row["usage"]["failed_requests"]
    assert count <= 12
    assert len(row["actors"]) == count + len(denied)
    if denied:
        assert (
            row["actors"][count:] == denied and count == 12 and row["status"] != "done"
        )
    return count


async def rescore():
    from .projects import CASES, base

    rows = []
    for case in CASES:
        for arm in run.ARMS:
            path = run.ROOT / f"{case}-{arm}.json"
            count = receipt(path)
            row = json.loads(path.read_bytes())
            assert row["case"] == case and row["arm"] == arm
            cfg = run.settings(arm)
            u = row["usage"]
            assert (
                u["model"] == cfg["model"]
                and u["tokens"] <= cfg["max_total_tokens"]
                and u["cost"] <= cfg["max_cost_usd"]
            )
            result = await base.grade(case, row["answer"], False)
            passed = bool(row["status"] == "done" and row["public"] and result["ok"])
            print(case, arm, passed, result.get("metrics"), flush=True)
            rows.append(
                {
                    "case": case,
                    "arm": arm,
                    "new": case in run.HELD,
                    "ok": passed,
                    "artifact": result["ok"],
                    "metrics": result.get("metrics"),
                    "axioms": result.get("axioms"),
                    "denied": len(row["actors"]) - count,
                    **u,
                }
            )
    run.freeze(run.ROOT / "scores.json", rows)


if __name__ == "__main__":
    with run.fixtures():
        run.spec()
        asyncio.run(rescore())
