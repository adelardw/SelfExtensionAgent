"""Cross-check the same local repair rules against prior proof and code failures."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare.projects import digest
from experiments.swarm_paper import projects as paper
from experiments.swarm_policy import projects as policy
from experiments.swarm_policy.followup import lock
from src.security.integrity import inspect

from .repair import search

ROOT = Path(__file__).resolve().parent


async def run():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    report = {}
    for suite, grader in [("swarm_paper", paper), ("swarm_policy", policy)]:
        path = ROOT.parent / suite
        checksums = json.loads((path / "summary.json").read_bytes())["sha256"]
        for file in sorted((path / "runs").glob("*.json")):
            if digest(file.read_bytes()) != checksums[file.name]:
                raise ValueError("Source changed")
            row = json.loads(file.read_bytes())
            if row["public"] or row["domain"] == "ml" or not row["source"]:
                continue
            case = row["case"]
            label = f"{suite}/{file.stem}"
            offset = None
            if row["domain"] == "math":
                with TemporaryDirectory() as d:
                    project = grader.build(Path(d), case)
                    offset = (
                        (Path(d) / project.reference).read_text()
                        + "\n"
                        + (Path(d) / "Goal.lean").read_text()
                    ).count("\n")

            async def verify(code, case=case, grader=grader):
                return await grader.grade(case, code, True)

            code, trace = await search(row["source"], verify, lean_offset=offset)
            report[label] = {
                "case": case,
                "trace": trace,
                "domain": row["domain"],
                "candidate": code if len(trace) > 1 else None,
            }
    lock(ROOT / "transfer.json", report)
    grades = {}
    for name, r in report.items():
        if r["candidate"]:
            grader = paper if name.startswith("swarm_paper/") else policy
            out = await grader.grade(r["case"], r["candidate"], False)
            grades[name] = out["ok"]
    lock(ROOT / "transfer_grades.json", grades)
    print(
        "Submissions",
        len(report),
        "tried",
        sum(len(r["trace"]) > 1 for r in report.values()),
        "grades",
        grades,
    )


if __name__ == "__main__":
    asyncio.run(run())
