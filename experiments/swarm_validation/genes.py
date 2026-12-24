"""One-bit clamps inside the live Joint planner, from the same natural failed draft."""

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.decision_trial import fork, run
from src.harness.coevolution import Joint

from . import projects
from .run import digest, save

ROOT = Path(__file__).parent / "genes"
BITS = ("pair", "effort", "context", "recall", "challenge", "reconstruct", "allowance")
ARMS = ("single", "swarm", *BITS)
TASKS = {"boundary": 0, "calibration": 1}


def jobs():
    items = [(c, m, a) for c in TASKS for m in range(2) for a in ARMS]
    random.Random(34954).shuffle(items)
    return items


def source(c):
    return projects.HERE / "runs" / f"{c}-{TASKS[c]}-swarm.json"


def seeds():
    out = []
    for c in TASKS:
        r = json.loads(source(c).read_text())
        first = next(p for p in r["previews"] if p["actor"] == "main")
        if first["ok"] is not False:
            raise ValueError(c)
        out.append([c, first["candidate"], r["initial"]])
    return out


def plan():
    if run.core.inspect()["status"] != "verified":
        raise RuntimeError("unverified")
    return {
        "script": digest(Path(__file__)),
        "kernel": run.F(run.core.source_hashes()),
        "seeds": seeds(),
        "models": projects.MODELS,
        "jobs": jobs(),
        "arms": ARMS,
        "configs": [{a: fork.config(m, a) for a in ARMS} for m in range(2)],
        "parents": {c: digest(source(c)) for c in TASKS},
        "protocol": "Freeze every public failure of the first owner's proposal in the previous project's swarm arm. Replay both models on both drafts. For each bit force its selected value to zero after selection at every decision. Do not change already allocated group size. Count clamps, packet and tool outcomes separately. No independent tasks or hidden feedback. One draw per cell. All checks mandatory.",
    }


def path(root, c, m, a):
    return root / f"{c}-{m}-{a}.json"


async def execute(job, spec, root, dry):
    c, m, a = job
    log = []
    choose = Joint.select
    original_name = run.name_for
    original_filter = Joint.filter

    def select(self, parent, role, **kw):
        g = choose(self, parent, role, **kw)
        after = list(g)
        if a in BITS and not (a == "pair" and kw.get("topology") is not None):
            after[BITS.index(a)] = 0
        log.append(
            {
                "kind": "select",
                "parent": parent,
                "role": role,
                "before": list(g),
                "after": after,
            }
        )
        return tuple(after)

    def filter_packet(self, actor, payload):
        sent = original_filter(self, actor, payload)
        log.append(
            {
                "kind": "packet",
                "actor": actor,
                "changed": sent != payload,
                "keys": sorted(sent),
            }
        )
        return sent

    def lookup(case, model, arm):
        return source(case) if run.RUNS != root else original_name(case, model, arm)

    with (
        patch.object(run, "name_for", lookup),
        patch.object(fork, "CASES", projects.CASES),
        patch.object(run, "Lab", projects.WithDeps if c == "calibration" else run.Lab),
        patch.object(Joint, "select", select),
        patch.object(Joint, "filter", filter_packet),
    ):
        await fork.execute(job, spec, root, dry=dry)
    save(path(root, c, m, a).with_suffix(".plans.json"), log)


async def preflight(spec):
    with TemporaryDirectory() as d:
        for c in TASKS:
            for m in range(2):
                await execute((c, m, "swarm"), spec, Path(d), True)


async def launch():
    sem = asyncio.Semaphore(4)

    async def one(idx, job):
        async with sem:
            if path(ROOT, *job).exists():
                return
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.swarm_validation.genes",
                "one",
                str(idx),
            )
            if await p.wait():
                raise RuntimeError(job)

    await asyncio.gather(*(one(idx, j) for idx, j in enumerate(jobs())))


async def grade():
    grades = {}
    records = []
    for c, m, a in jobs():
        row = json.loads(path(ROOT, c, m, a).read_text())
        records.append(row)
        values = grades.setdefault(c, {})
        for sha, code in row["candidates"].items():
            if sha in values:
                continue
            with TemporaryDirectory() as d:
                result = await projects.graded(
                    projects.CASES[c], code, True, Path(d).resolve()
                )
                values[sha] = {"ok": result["ok"]}
    save(ROOT / "grade.json", {"checks": grades, "input": run.F(records)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "live", "one", "score"))
    p.add_argument("index", type=int, nargs="?")
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    file = ROOT / "plan.json"
    with patch.multiple(run, CASES=projects.CASES, MODELS=projects.MODELS):
        spec = plan()
        if args.action == "freeze":
            asyncio.run(preflight(spec))
            run.core.freeze(file, spec)
        elif json.loads(file.read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("manifest mismatch")
        elif args.action == "one":
            asyncio.run(execute(jobs()[args.index], spec, ROOT, False))
        elif args.action == "live":
            asyncio.run(launch())
        else:
            asyncio.run(grade())
