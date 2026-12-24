"""Offline-only checks. No cloud requests or changes to the immutable field records."""

import argparse
import asyncio
import json
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime import audit as previous

from .run import CASES, ROOT, manifest, run, study


def panel(later, active):
    run.demand(active == run.core.source_hashes(), "unexpected runtime")
    with patch.object(
        run.core, "source_hashes", return_value=previous.stress_version(active)
    ):
        expected = run.core.fingerprint(manifest())
    run.demand(
        expected == run.core.fingerprint(run.read(ROOT / "manifest.json")),
        "protocol drift",
    )
    return ROOT, CASES


def paired(rows, other, without_lean=False):
    selected = {(r["case"], r["model"], r["arm"]): r["ok"] for r in rows}
    keys = [
        (name, m)
        for name, c in CASES.items()
        for m in run.MODELS
        if not without_lean or c.domain != "lean"
    ]
    table = Counter()
    for c, m in keys:
        left, right = selected[c, m, "recursive"], selected[c, m, other]
        table[
            "wins"
            if left > right
            else "losses"
            if left < right
            else "both"
            if left
            else "neither"
        ] += 1
    return dict(table)


def summarize(rows):
    report = {}
    for arm in run.ARMS:
        entries = [r for r in rows if r["arm"] == arm]
        events = Counter()
        errors = Counter()
        verified = []
        methods = Counter()
        for row in entries:
            raw = run.read(
                ROOT / f"{row['case']}-{run.MODELS.index(row['model'])}-{arm}.json"
            )
            for event in raw["events"]:
                kind = event["kind"]
                if kind == "stress-test":
                    label = (
                        "unavailable"
                        if not event["available"]
                        else "risk"
                        if event["signals"]
                        else "clear"
                    )
                    events[event["role"] + "_" + label] += 1
                elif kind == "crosscheck-replace":
                    events["replaced_" + event["method"]] += 1
                    verified.append([row["case"], row["model"], row["ok"]])
                elif kind in (
                    "stress-retain",
                    "crosscheck-retain",
                    "crosscheck-reject",
                ):
                    events[kind + "_" + event["reason"]] += 1
                elif kind == "swarm-choice" and event["stage"] == "stress":
                    events["route_" + str(event["selected"])] += 1
                elif kind == "method-preview":
                    methods[
                        event["method"] + ("_pass" if event["ok"] else "_fail")
                    ] += 1
                elif kind in ("repair-stall", "crosscheck-abstain", "crosscheck-plan"):
                    events[kind] += 1
            if row["ok"]:
                continue
            if not row["within"]:
                errors["limits"] += 1
            elif row["public"] and not row["grade"]:
                errors["public_only"] += 1
            elif not row["public"]:
                errors["not_public"] += 1
            else:
                errors["not_delivered"] += 1
        report[arm] = {
            "events": dict(events),
            "errors": dict(errors),
            "methods": dict(methods),
            "no_calls": sum(r["calls"] == 0 for r in entries),
            "replacements_and_final_outcome": verified,
            "python": sum(r["ok"] and r["domain"] != "lean" for r in entries),
            "seconds": round(sum(r["seconds"] for r in entries), 3),
        }
    return report


def check(regrade=False):
    with study(), patch.object(previous, "panel", panel):
        totals = previous.audit()
        if regrade:
            asyncio.run(previous.regrade(True))
    scores = run.read(ROOT / "scores.json")
    rows = scores["rows"]
    for other in run.ARMS[:-1]:
        pairs = paired(rows, other)
        values = scores["comparisons"][other]
        run.demand(
            all(pairs.get(k, 0) == values[k] for k in ("wins", "losses")), "pairs"
        )
    return {
        "totals": totals,
        "comparisons": scores["comparisons"],
        "python_pairs": {a: paired(rows, a, True) for a in run.ARMS[:-1]},
        "diagnostics": summarize(rows),
    }


def numeric_check():
    from . import numeric

    frozen = previous.numeric_version(run.core.source_hashes())
    with patch.object(run.core, "source_hashes", return_value=frozen):
        return numeric.audit()


def holdout_check():
    from . import holdout

    frozen = previous.holdout_version(run.core.source_hashes())
    with patch.object(run.core, "source_hashes", return_value=frozen):
        return holdout.audit()


def transfer_check():
    from . import transfer

    frozen = previous.stress_version(run.core.source_hashes())
    with patch.object(run.core, "source_hashes", return_value=frozen):
        return transfer.audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regrade", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    if args.regrade and args.transfer:
        parser.error("--regrade is for the main study only")
    print(
        json.dumps(transfer_check() if args.transfer else check(args.regrade), indent=2)
    )
