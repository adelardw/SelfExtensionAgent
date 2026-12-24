"""Retrospective test sensitivity, never a new end-to-end score or training data."""

import asyncio
import json
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps
from src.harness import stress
from src.harness.probes import probe

from . import audit, transfer
from .run import BASE, CASES, CONTROL, ROOT, run


async def sensitivity(code, public):
    events = []

    async def call(fn):
        return await fn()

    search = NS(
        current=lambda: True,
        verification=NS(current=lambda _: True),
        record=lambda _kind, **row: events.append(row),
        mark_disputed=lambda _: None,
        probe_candidate=probe,
        o=NS(control=NS(deadline_at=None, call=call)),
    )
    await stress.sensitivity(search, code, public)
    if not events:
        return "unsupported"
    event = events[0]
    if not event["baseline"] or event["inconclusive"]:
        return "unavailable"
    return "survived" if event["survived"] else "killed"


async def replay():
    active = run.core.source_hashes()
    run.demand(run.core.inspect()["status"] == "verified", "integrity")
    audit.check()
    audit.transfer_check()
    rows = []
    ws = NS(prepare_probe_dependencies=copy_deps)
    for folder, cases in ((ROOT, CASES), (transfer.ROOT, transfer.CASES)):
        for name, c in cases.items():
            spec = stress.plan(c.goal())
            if folder == ROOT and not spec:
                continue
            if spec:
                signals = await stress.challenge(ws, spec, CONTROL[name])
                run.demand(signals == (), "positive control: " + name)
            for path in sorted(folder.glob(f"{name}-*-*.json")):
                raw = run.read(path)
                if not raw["public"]:
                    continue
                row = {
                    "case": name,
                    "arm": raw["arm"],
                    "hash": run.core.fingerprint(raw),
                }
                if spec:
                    # Same driver, restoring the original grid and omitting the new law.
                    with patch.object(stress, "SCALES", stress.SCALES[:-2]):
                        before = await stress.challenge(
                            ws, stress.replace(spec, unit=False), raw["answer"]
                        )
                    after = await stress.challenge(ws, spec, raw["answer"])
                    run.demand(
                        before is not None and after is not None,
                        "incomplete comparison",
                    )
                    row.update(before=before, after=after)
                else:
                    row["mutation"] = await sensitivity(raw["answer"], c.public)
                rows.append(row)
    grades = {
        r["hash"]: r["grade"]
        for root in (ROOT, transfer.ROOT)
        for r in run.read(root / "scores.json")["rows"]
    }
    report = Counter()
    for row in rows:
        row["grade"] = grades[row["hash"]]
        group = "pass" if row["grade"] else "fail"
        if "mutation" in row:
            report[group + "_" + row["mutation"]] += 1
        else:
            report[group + "_total"] += 1
            for key in ["before", "after"]:
                report[group + "_" + key] += int(bool(row[key]))
    run.demand(active == run.core.source_hashes(), "runtime changed")
    run.core.freeze(
        BASE / "refinement-final.json",
        {"source": run.core.fingerprint(active), "rows": rows, "report": dict(report)},
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(replay())
