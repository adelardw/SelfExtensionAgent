"""Separate retrospective repairs on files that did not pass the public workspace check."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_paper import experiment as pilot
from experiments.swarm_policy.followup import lock

from .projects import CASES, fixtures, original
from .repair import search
from .run import ROOT, design


def lean_offset(case):
    with TemporaryDirectory() as d:
        path = Path(d)
        p = original.build(path, case)
        return (
            (path / p.reference).read_text() + "\n" + (path / "Goal.lean").read_text()
        ).count("\n")


async def proposals(rows):
    results = {}
    for row in rows:
        case = row["case"]
        if row["public"] or not row["source"]:
            continue
        key = f"{row['rep']}-{case}-{row['arm']}"

        async def verify(source, case=case):
            return await original.grade(case, source, True)

        source, trials = await search(
            row["source"],
            verify,
            lean_offset=lean_offset(case) if row["domain"] == "math" else None,
        )
        chosen = source if len(trials) > 1 else None
        results[key] = {
            "base_sha": row["sha"],
            "trace": trials,
            "candidate": chosen,
            "selected_sha": digest(chosen.encode()) if chosen else None,
        }
        print(key, len(trials) - 1, trials[-1], flush=True)
    return results


async def run():
    with fixtures(), patch.multiple(pilot, ROOT=ROOT, RUNS=ROOT / "runs", CASES=CASES):
        m = design()
        if m != json.loads((ROOT / "manifest.json").read_bytes()):
            raise RuntimeError("Inputs changed")
        with pilot.cohort():
            rows = pilot.load_rows(m)
            sums = {
                pilot.engine.cell(*j).name: digest(pilot.engine.cell(*j).read_bytes())
                for j in m["plan"]
            }
            if sums != json.loads((ROOT / "committed.json").read_bytes()):
                raise ValueError("Submission changed")
            results = await proposals(rows)
            lock(ROOT / "proposals.json", results)
            extra = {}
            for name, r in results.items():
                if r["candidate"]:
                    res = await original.grade(
                        name.split("-")[1], r["candidate"], False
                    )
                    extra[name] = {"pass": res["ok"], "axioms": res.get("axioms")}
            lock(ROOT / "extra.json", extra)
            print("Extra evaluation", extra)


if __name__ == "__main__":
    asyncio.run(run())
