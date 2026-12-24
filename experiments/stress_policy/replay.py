"""Diagnostic, retrospective replay. Only raw public-positive Python solutions are inputs."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from experiments.collective_runtime import audit, fresh_tasks, run
from experiments.field_trial.checks import copy_deps
from src.harness.stress import challenge, plan


async def replay():
    active = run.core.source_hashes()
    run.demand(run.core.inspect()["status"] == "verified", "integrity")
    findings = []
    for later, cases in ((False, run.CASES), (True, fresh_tasks.CASES)):
        root = run.BASE / ("fresh" if later else "runs")
        for name, c in cases.items():
            if c.domain == "lean":
                continue
            spec = plan(c.goal())
            ws = SimpleNamespace(prepare_probe_dependencies=copy_deps)
            for path in sorted(root.glob(f"{name}-*-*.json")):
                raw = run.read(path)
                if not raw["public"]:
                    continue
                signals = await challenge(ws, spec, raw["answer"]) if spec else None
                findings.append(
                    {
                        "panel": root.name,
                        "case": name,
                        "arm": raw["arm"],
                        "hash": run.core.fingerprint(raw),
                        "signals": signals,
                    }
                )
    run.demand(active == run.core.source_hashes(), "source drift")
    # Independent labels enter the process only after every prediction is fixed.
    grades = {}
    for later in (False, True):
        audit.audit(later)
        path = run.BASE / ("fresh" if later else "runs") / "scores.json"
        grades.update({r["hash"]: r["grade"] for r in run.read(path)["rows"]})
    for row in findings:
        row["grade"] = grades[row["hash"]]
    report = {}
    for arm in (*run.ARMS, "all"):
        report[arm] = dict(
            Counter(
                ("correct" if r["grade"] else "incorrect")
                + (
                    "_unavailable"
                    if r["signals"] is None
                    else "_flagged"
                    if r["signals"]
                    else "_clear"
                )
                for r in findings
                if arm == "all" or r["arm"] == arm
            )
        )
    print(json.dumps(report, indent=2))
    run.core.freeze(
        Path(__file__).with_name("replay-final.json"),
        {"source": run.core.fingerprint(active), "rows": findings, "report": report},
    )


if __name__ == "__main__":
    asyncio.run(replay())
