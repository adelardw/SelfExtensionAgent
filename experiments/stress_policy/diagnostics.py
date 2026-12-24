"""Descriptive analysis. Report all attempts first. Matched subsets cannot undo non-random outages."""

import json
from collections import Counter

from . import audit, holdout, numeric, transfer
from .run import ROOT, run


def inspect(root, totals):
    groups = {}
    events = Counter()
    for r in run.read(root / "scores.json")["rows"]:
        key = (r["case"], r["model"])
        item = run.read(
            root / f"{r['case']}-{run.MODELS.index(r['model'])}-{r['arm']}.json"
        )
        run.demand(run.core.fingerprint(item) == r["hash"], "inconsistent raw trial")
        u = item["usage"]
        groups.setdefault(key, {})[r["arm"]] = {
            "429": any(p[2] == 429 for p in item["problems"]),
            "failed_request": bool(u["failed_requests"]),
            "estimated_cost": u["cost_estimated"],
            "uncached": u["tokens_in"] - u["cached_tokens"],
            "ok": r["ok"],
        }
        if r["arm"] == "recursive":
            for event in item["events"]:
                kind = event["kind"]
                if kind in {
                    "stress-test",
                    "stress-replan",
                    "public-sensitivity",
                    "crosscheck-replace",
                    "repair-stall",
                    "crosscheck-compare",
                    "repair-choice",
                    "crosscheck-abstain",
                }:
                    events[kind] += 1
                    if kind == "crosscheck-replace":
                        events[
                            "replacement_passed" if r["ok"] else "replacement_failed"
                        ] += 1
                    if kind == "public-sensitivity" and event.get("survived"):
                        events["surviving_mutant"] += 1
    run.demand(all(set(g) == set(run.ARMS) for g in groups.values()), "unpaired")
    clean = [
        g
        for g in groups.values()
        if not any(t["failed_request"] or t["429"] for t in g.values())
    ]
    for arm in run.ARMS:
        totals[arm].update(
            {
                k: sum(g[arm][k] for g in groups.values())
                for k in ("429", "failed_request", "estimated_cost", "uncached")
            }
        )
        totals[arm]["on_matched_subset"] = sum(g[arm]["ok"] for g in clean)
    return {
        "by_arm": totals,
        "matched_cells": len(clean),
        "recursive_events": dict(events),
    }


def report():
    panels = {
        "runs": inspect(ROOT, audit.check()["totals"]),
        "transfer": inspect(transfer.ROOT, audit.transfer_check()["totals"]),
        "holdout": inspect(holdout.ROOT, audit.holdout_check()),
        "numeric": inspect(numeric.ROOT, audit.numeric_check()),
    }
    totals = [values for p in panels.values() for values in p["by_arm"].values()]
    return {
        "panels": panels,
        "aggregate_usage": {
            k: round(sum(t[k] for t in totals), 8)
            for k in (
                "within",
                "calls",
                "tokens",
                "cost",
                "uncached",
                "estimated_cost",
                "429",
                "failed_request",
            )
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
