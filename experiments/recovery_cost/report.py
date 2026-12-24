"""Audit the sealed comparisons offline. No provider, grader or answer repair."""

import asyncio
import json
import sys
from collections import Counter
from statistics import median
from unittest.mock import patch

from experiments.collective_runtime.audit import (
    recovery_delivery_version,
    recovery_pilot_version,
)
from experiments.independent_references import report as archived

from . import controlled, transfer
from . import run as fresh
from .run import run


def audit(study=fresh):
    historical = study is fresh or study is controlled
    sources = run.core.source_hashes()
    version = recovery_pilot_version if historical else recovery_delivery_version
    runtime = patch.object(run.core, "source_hashes", return_value=version(sources))
    with study.study(), runtime:
        manifest = study.manifest()
        for arms in manifest["settings"].values():
            before, after = arms["previous"], arms["recursive"]
            if before.get("swarm_recovery") is not False or after != {
                **before,
                "swarm_recovery": True,
            }:
                raise ValueError("unmatched settings")
        data = archived._audit(study.ROOT, manifest)
        for row in data:
            if study is controlled:
                paths = controlled.CASES[row["case"]].targets
                writes = ["fixed-start:" + p for p in paths]
                # Auxiliary work may start after the first module. Every main
                # write is fixed, in order, before the first live owner turn.
                actors = row["actors"]
                if (
                    [a for a in actors if a.startswith("fixed-start:")] != writes
                    or (
                        "main" in actors
                        and actors.index("main") < actors.index(writes[-1])
                    )
                    or actors[0] != writes[0]
                ):
                    raise ValueError("unequal start")
            if row["arm"] == "previous" and any(
                e["kind"].startswith("recovery-") for e in row["events"]
            ):
                raise ValueError("baseline contamination")
        return data


def calibration(runs):
    """Cost of completed decisions, including triggered verification and follow-ups."""
    fields = ("tokens", "calls", "seconds", "usd")
    totals = {}
    for row in runs:
        quotes = []
        action = None
        for event in row["events"]:
            if event["kind"] == "recovery-choice":
                stage = event["stage"]
                selected = event["selected"]
                if selected == "return" or (
                    stage == "decomposition" and selected != "components"
                ):
                    continue
                price = event["costs"][selected]
                if stage == "component-wave":
                    if action != "components":
                        raise ValueError("unscoped component batch")
                    quotes.append(price)
                else:
                    action = selected
                    quotes = [price]
            elif event["kind"] == "recovery-result":
                if action != event["action"]:
                    raise ValueError("unmatched recovery telemetry")
                # The first estimate compares decomposition to a whole-file
                # edit. Actual wave quotes replace it, never charge it twice.
                charged = quotes[1:] if len(quotes) > 1 else quotes
                count = totals.setdefault(action, Counter())
                count["n"] += 1
                for field in fields:
                    estimate = sum(q[field] for q in charged)
                    count["quoted_" + field] += estimate
                    count["over_" + field] += event[field] > estimate + 1e-10
                action = None
    return totals


def diagnostics(rows):
    runs = [r for r in rows if r["arm"] == "recursive"]
    choices = [[e for e in r["events"] if e["kind"] == "recovery-choice"] for r in runs]
    attempts = [
        [e for e in r["events"] if e["kind"] == "recovery-result"] for r in runs
    ]
    totals = {}
    for method in sorted({e["action"] for group in attempts for e in group}):
        events = [e for group in attempts for e in group if e["action"] == method]
        totals[method] = {
            "n": len(events),
            **{
                k: round(sum(e[k] for e in events), 9)
                for k in ("calls", "tokens", "seconds", "usd", "passed", "progress")
            },
        }
    # For interpretation only. All rows, including 429s, stay in the main estimate.
    limited = {
        (r["case"], r["model"]) for r in rows if any(p[2] == 429 for p in r["problems"])
    }
    paired = [r for r in rows if (r["case"], r["model"]) not in limited]
    before = {(r["case"], r["model"]): r for r in rows if r["arm"] == "previous"}
    pairs = [(before[r["case"], r["model"]], r) for r in runs]
    prices = {}
    for metric in ("cost", "calls", "tokens"):
        delta = [b["usage"][metric] - a["usage"][metric] for a, b in pairs]
        prices[metric] = {
            "lower": sum(v < 0 for v in delta),
            "higher": sum(v > 0 for v in delta),
            "median_change": round(median(delta), 9),
        }
    return {
        "paired_resource_change": prices,
        "tokens_by_domain": {
            domain: [
                sum(
                    r["usage"]["tokens"]
                    for r in rows
                    if r["domain"] == domain and r["arm"] == arm
                )
                for arm in ("previous", "recursive")
            ]
            for domain in sorted({r["domain"] for r in rows})
        },
        "discordant": [
            {
                "case": b["case"],
                "model": b["model"],
                "new_success": b["ok"],
                "methods": [e["action"] for e in events],
            }
            for (a, b), events in zip(pairs, attempts, strict=True)
            if a["ok"] != b["ok"]
        ],
        "runs_with_choice": sum(bool(g) for g in choices),
        "runs_with_results": sum(bool(g) for g in attempts),
        "switched": sum(len({e["action"] for e in g}) > 1 for g in attempts),
        "choices": Counter(e["selected"] for g in choices for e in g),
        "stages": Counter(e["stage"] for g in choices for e in g),
        "excluded": Counter(
            k for g in choices for e in g for k in e["excluded"].values()
        ),
        "attempts": totals,
        "calibration": calibration(runs),
        "sensitivity_without_429_pairs": {
            "pairs": len(paired) // 2,
            **{
                arm: sum(r["ok"] for r in paired if r["arm"] == arm)
                for arm in ("previous", "recursive")
            },
        },
    }


def summary(study=fresh):
    rows = audit(study)
    with study.study():
        arms = archived.describe(rows)
        if study is controlled:
            for arm, counts in arms.items():
                counts["delegated"] = sum(
                    any(
                        a != "main" and not a.startswith("fixed-start:")
                        for a in r["actors"]
                    )
                    for r in rows
                    if r["arm"] == arm
                )
        return {
            "arms": arms,
            "comparison": run.compare(rows, "previous"),
            "diagnostics": diagnostics(rows),
        }


async def replay_mutations():
    from experiments.independent_references import mutations

    current = await mutations.experiment()
    sealed = run.run.read(mutations.ROOT / "mutations.json")
    if (
        sealed["policy"] != run.core.fingerprint(archived.delivery_sources())
        or current["script"] != sealed["script"]
        or current["rows"] != sealed["rows"]
    ):
        raise ValueError("archived mutation replay mismatch")
    return mutations.summary(current)


async def regrade():
    """Re-run only the external grader. Keep the primary receipts immutable."""
    data = audit(transfer)
    differences = []
    for row in data:
        grade = await run.grade(transfer.CASES[row["case"]], row["answer"], True)
        if (row["hidden"], row["timeout"]) != (
            grade["ok"],
            bool(grade.get("timed_out")),
        ):
            differences.append(
                {
                    "hash": row["hash"],
                    "case": row["case"],
                    "arm": row["arm"],
                    "model": row["model"],
                    "passed": grade["ok"],
                    "timeout": bool(grade.get("timed_out")),
                }
            )
    return {
        "scores": run.core.fingerprint(run.run.read(transfer.ROOT / "scores.json")),
        "n": len(data),
        "differences": differences,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["mutations"]:
        print(asyncio.run(replay_mutations()))
    elif sys.argv[1:] == ["regrade"]:
        print(json.dumps(asyncio.run(regrade()), indent=2))
    elif sys.argv[1:] in ([], ["controlled"], ["transfer"]):
        study = {"controlled": controlled, "transfer": transfer}.get(
            sys.argv[-1], fresh
        )
        print(json.dumps(summary(study), indent=2))
    else:
        raise ValueError(
            "expected no arguments, controlled, transfer, regrade or mutations"
        )
