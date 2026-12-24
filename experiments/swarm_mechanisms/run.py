"""Bounded full-harness replication. Uses the same trial and scoring path as before."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_paper import experiment as pilot
from experiments.swarm_policy.followup import lock
from experiments.project_compare.projects import digest

from .projects import CASES, fixtures

ROOT = Path(__file__).resolve().parent


def design():
    spec = pilot.manifest()
    paths = [
        ROOT / "protocol.md",
        ROOT / "run.py",
        ROOT / "projects.py",
        ROOT.parent / "swarm_loops/Routing.lean",
        ROOT.parent / "swarm_paper/projects.py",
        ROOT.parent / "swarm_paper/experiment.py",
        ROOT.parent / "project_compare/evaluate.py",
        ROOT.parent / "project_compare/projects.py",
        ROOT.parent / "tool_transfer/run.py",
        ROOT.parent / "swarm_policy/run.py",
    ]
    spec["files"].update(
        {str(p.relative_to(ROOT.parent)): digest(p.read_bytes()) for p in paths}
    )
    if len(spec["plan"]) != 24 or spec["cap_usd"] > 0.216:
        raise ValueError("Unexpected trial limits")
    return spec


async def run(live=False, score=False):
    with fixtures(), patch.multiple(pilot, ROOT=ROOT, RUNS=ROOT / "runs", CASES=CASES):
        m = design()
        path = ROOT / "manifest.json"
        if (live or score) and not path.exists():
            raise ValueError("Lock before running")
        lock(path, m)
        print(
            "Manifest",
            digest(path.read_bytes()),
            len(m["plan"]),
            m["cap_usd"],
            flush=True,
        )
        with pilot.cohort():
            if live:
                pilot.RUNS.mkdir(exist_ok=True)
                await pilot.generate(m)
            if live or score:
                rows = pilot.load_rows(m)
                lock(
                    ROOT / "committed.json",
                    {
                        pilot.engine.cell(*j).name: digest(
                            pilot.engine.cell(*j).read_bytes()
                        )
                        for j in m["plan"]
                    },
                )
                if not any(r["usage"]["calls"] for r in rows):
                    raise RuntimeError("No completions")
            if score:
                await pilot.score(m)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    p.add_argument("--score", action="store_true")
    asyncio.run(run(**vars(p.parse_args())))
