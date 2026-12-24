"""Replay replacement gate on every eligible numeric public pass, not just failures."""

import argparse
import asyncio
import json
from collections import Counter
from types import SimpleNamespace as NS

from experiments.field_trial.checks import copy_deps
from src.harness import stress
from src.harness.crosscheck import fingerprint

from . import audit, holdout
from .run import BASE, CASES, CONTROL, ROOT, run


async def replay(*, transfer=False):
    active = run.core.source_hashes()
    run.demand(run.core.inspect()["status"] == "verified", "integrity")
    if transfer:
        from . import numeric

        audit.numeric_check()
        panels = ((numeric.ROOT, numeric.CASES, numeric.CONTROL),)
        output = "stable-numeric.json"
    else:
        audit.check()
        audit.holdout_check()
        panels = (
            (ROOT, CASES, CONTROL),
            (holdout.ROOT, holdout.CASES, holdout.CONTROL),
        )
        output = "stable.json"
    rows = []
    ws = NS(prepare_probe_dependencies=copy_deps)
    for folder, cases, control in panels:
        for name, c in cases.items():
            spec = stress.plan(c.goal())
            if not spec or not spec.arrays:
                continue
            signals = await stress.challenge(ws, spec, control[name], review=True)
            run.demand(signals == (), "positive control: " + name)
            for path in sorted(folder.glob(f"{name}-*-*.json")):
                raw = run.read(path)
                if not raw["public"]:
                    continue
                signals = await stress.challenge(ws, spec, raw["answer"], review=True)
                run.demand(signals is not None, "incomplete comparison")
                rows.append(
                    {
                        "case": name,
                        "arm": raw["arm"],
                        "hash": run.core.fingerprint(raw),
                        "replaced": any(
                            e["kind"] == "crosscheck-replace"
                            and e["replacement"] == fingerprint(raw["answer"])
                            for e in raw["events"]
                        ),
                        "signals": signals,
                    }
                )
    grades = {
        r["hash"]: r["grade"]
        for root, _, _ in panels
        for r in run.read(root / "scores.json")["rows"]
    }
    report = Counter()
    for row in rows:
        row["grade"] = grades[row["hash"]]
        group = "pass" if row["grade"] else "fail"
        report[group + "_total"] += 1
        report[group + "_flagged"] += int(bool(row["signals"]))
        if row["replaced"]:
            report["replacements"] += 1
            report["replacements_flagged"] += int(bool(row["signals"]))
    run.demand(active == run.core.source_hashes(), "runtime changed")
    run.core.freeze(
        BASE / output,
        {"source": run.core.fingerprint(active), "rows": rows, "report": dict(report)},
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--numeric", action="store_true")
    asyncio.run(replay(transfer=parser.parse_args().numeric))
