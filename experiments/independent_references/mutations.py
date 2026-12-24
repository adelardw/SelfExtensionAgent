"""Diagnostic positive and negative controls for errors common to both peers."""

import asyncio
from collections import Counter
from pathlib import Path

from src.harness.project_probes import compile_project, resolve, run_panel
from src.harness.references import compare, observe

from . import report, transfer
from .run import CASES, ROOT, run

# Apply all faults to every eligible public contract, never use these
# expressions to construct the policy's input distributions.
FAULTS = {
    "control": "False",
    "duplicates": "len(set(x)) != len(x)",
    "negative": "any(v < 0 for v in x)",
    "zero": "0 in x",
    "even": "len(x) % 2 == 0",
    "long": "len(x) >= 10",
}


def mutate(files, owners, condition):
    changed = files.copy()
    for name, module in owners.items():
        path = module.replace(".", "/") + ".py"
        saved = "_original_" + name
        changed[path] += (
            f"\n{saved} = {name}\ndef {name}(x):\n    return {saved}(x) + int({condition})\n"
        )
    return changed


def eligible():
    for tasks, archive in [
        (CASES, report.audit()),
        (transfer.CASES, report.audit_transfer()),
    ]:
        for name, task in tasks.items():
            project = compile_project(task.goal(), task.targets, ["public"])
            refs = project.references if project else None
            if not refs or not refs.panel or len(refs.panel[0].names) != 2:
                continue
            row = next(r for r in archive if r["case"] == name and r["ok"])
            yield name, task, project, row


async def experiment():
    rows = []
    for name, task, project, row in eligible():
        owners = resolve(row["answer"], project.functions)
        assert owners and len(owners) == 2
        panel = project.references.panel
        requests = [(n, c.args) for c in panel for n in c.names]
        for fault, condition in FAULTS.items():
            files = mutate(row["answer"], owners, condition)
            public = await run.grade(task, files)
            hidden = await run.grade(task, files, True)
            outcomes = await run_panel(files, project.laws, project.cases, owners, None)
            obs = await observe(files, requests, None)
            if (
                not obs
                or not outcomes
                or public.get("timed_out")
                or hidden.get("timed_out")
            ):
                raise ValueError("unavailable observation")
            failures, shared, unknown = compare(panel, obs)
            rows.append(
                {
                    "case": name,
                    "hash": row["hash"],
                    "fault": fault,
                    "public": public["ok"],
                    "hidden": hidden["ok"],
                    "relation": not any(outcomes),
                    "failed": len(failures),
                    "shared": shared,
                    "unknown": unknown,
                }
            )
    return {
        "rows": rows,
        "policy": run.core.fingerprint(run.core.source_hashes()),
        "script": run.core.fingerprint(Path(__file__).read_text()),
    }


def summary(data):
    return Counter(
        (r["public"], r["relation"], r["hidden"], bool(r["shared"]))
        for r in data["rows"]
    )


if __name__ == "__main__":
    result = asyncio.run(experiment())
    run.core.freeze(ROOT / "mutations.json", result)
    print(summary(result))
