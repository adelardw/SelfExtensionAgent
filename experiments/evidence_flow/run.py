"""Fresh tasks with four fixed configurations and immutable hidden labels."""

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.decision_trial import run, score
from experiments.field_trial.checks import copy_deps
from experiments.swarm_validation import projects
from src.coding.swarm_search import SwarmSearch

from .cases import CASES

HERE = Path(__file__).parent
OUT = HERE / "runs"
ARMS = ("single", "prior", "checks", "flow")
base = run.config
F = run.F


def config(m, arm):
    cfg = base(m, arm)
    cfg.update(swarm_evidence_flow=arm == "flow", swarm_contract_scope=arm != "prior")
    return cfg


def jobs():
    rows = [[key, m, a] for key in CASES for m in range(2) for a in ARMS]
    random.Random(6813).shuffle(rows)
    return rows


def plan():
    spec = run.manifest()
    spec["scripts"].update(
        {
            str(p.relative_to(HERE.parent)): F(p.read_text())
            for p in (
                HERE / "run.py",
                HERE / "cases.py",
                projects.HERE.parent / "projects.py",
                run.HERE / "ml_runtime.py",
            )
        }
    )
    spec["comparison"] = (
        "Four configurations. Single has new checks. Prior has neither change. Checks adds contract scope and negative tests. Flow adds routing. One trajectory per cell, no retry. Independent labels only after freeze. No training. Primary paired comparison flow vs single, then flow vs checks. Public source releases, one new file each. Complexity not independently certified."
    )
    return spec


async def one(job):
    task = job[0]
    original = SwarmSearch.record
    events = []

    def record(self, kind, **event):
        if kind in {
            "verification-plan",
            "verification",
            "contract-final",
            "exchange-input",
            "recursive-route",
            "recursive-offer",
            "recursive-narrow",
            "recursive-return",
            "repair-delta",
            "recovery-choice",
            "recursive-partial-return",
            "recursive-lattice-result",
        }:
            fields = {
                "actor",
                "base",
                "edge",
                "source",
                "fact_digest",
                "origin",
                "fixes",
                "protect",
                "reason",
                "parent",
                "value",
                "donor",
                "available",
                "passed",
                "inconclusive",
                "families",
                "cases",
                "ok",
                "selected",
                "outcome",
                "matched",
                "reward",
            }
            events.append(
                {"kind": kind, **{k: v for k, v in event.items() if k in fields}}
            )
        return original(self, kind, **event)

    class ML(projects.WithDeps):
        @staticmethod
        def prepare_probe_dependencies(root):
            copy_deps(root)

    target = run.name_for(*job)
    if target.exists() or target.with_suffix(".started").exists():
        raise ValueError("No second attempts")
    lab = ML if CASES[task].domain == "ml" else run.Lab
    with patch.object(run, "Lab", lab), patch.object(SwarmSearch, "record", record):
        await run.solve(*job)
    run.core.guard_text(json.dumps(events))
    run.core.freeze(target.with_suffix(".events.json"), events)


async def launch():
    slots = asyncio.Semaphore(3)

    async def execute(i, job):
        path = run.name_for(*job)
        if path.exists() and path.with_suffix(".events.json").exists():
            return
        async with slots:
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.evidence_flow.run", "one", str(i)
            )
            if await p.wait():
                raise RuntimeError(job)

    await asyncio.gather(*(execute(i, job) for i, job in enumerate(jobs())))


async def grade():
    rows = score.read_all()
    checks = {}
    for row in rows:
        key = row["case"]
        grades = checks.setdefault(key, {})
        for sha, body in row["candidates"].items():
            if sha in grades:
                continue
            with TemporaryDirectory() as d:
                r = await projects.graded(CASES[key], body, True, Path(d).resolve())
                if "No module named" in r["output"] and "sklearn" in r["output"]:
                    raise RuntimeError("Check dependencies")
                grades[sha] = {"ok": r["ok"]}
        print(key, len(grades), flush=True)
    run.core.freeze(
        HERE / "grades.json",
        {
            "input": F(rows),
            "checks": checks,
            "events": F(
                [read(run.name_for(*job).with_suffix(".events.json")) for job in jobs()]
            ),
        },
    )


def read(p):
    return json.loads(p.read_text())


def context():
    return patch.multiple(
        run,
        CASES=CASES,
        MODELS=projects.MODELS,
        RUNS=OUT,
        ARMS=ARMS,
        jobs=jobs,
        config=config,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("step", choices=("freeze", "live", "one", "grade"))
    arg.add_argument("id", type=int, nargs="?")
    args = arg.parse_args()
    file = HERE / "manifest.json"
    with (
        context(),
        patch.multiple(
            score,
            HERE=HERE,
            MODELS=projects.MODELS,
            CASES=CASES,
            manifest=plan,
            jobs=jobs,
            config=config,
        ),
    ):
        if args.step == "freeze":
            OUT.mkdir(exist_ok=True)
            for c in CASES.values():
                root = run.sources.tree(c.repo)
                if (root / c.target).exists() or not (root / c.reference).is_file():
                    raise RuntimeError(c.target)
            run.core.freeze(file, plan())
        elif read(file) != json.loads(json.dumps(plan())):
            raise RuntimeError("protocol drift")
        elif args.step == "live":
            asyncio.run(launch())
        elif args.step == "one":
            asyncio.run(one(jobs()[args.id]))
        elif args.step == "grade":
            asyncio.run(grade())
