"""Freeze, execute and independently score the transfer cohort. No model access without --live."""

import argparse
import asyncio
import json
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_policy import run as engine
from experiments.swarm_policy.analyze import summarize
from experiments.swarm_policy.followup import lock
from experiments.swarm_policy.train import MODEL

from .projects import CASES, ROOT, VERSIONS, build, grade

RUNS = ROOT / "runs"


def plan():
    for rep in range(2):
        for i, case in enumerate(CASES):
            arms = engine.ARMS
            order = arms[i % 4 :] + arms[: i % 4]
            for arm in order if not rep else reversed(order):
                yield [rep, case, arm]


def fingerprint(root):
    tree = {
        str(f.relative_to(root)): digest(f.read_bytes())
        for f in root.rglob("*")
        if f.is_file()
    }
    return digest(json.dumps(tree, sort_keys=True).encode())


def manifest():
    if engine.inspect()["status"] != "verified" or any(
        version(k) != v for k, v in VERSIONS.items()
    ):
        raise RuntimeError("Dependency or integrity failure")
    inputs = {}
    for case in CASES:
        with TemporaryDirectory() as d:
            root = Path(d)
            p = build(root, case)
            inputs[case] = {
                "domain": p.domain,
                "goal": p.goal,
                "target": p.target,
                "reference": p.reference,
                "sha": fingerprint(root),
            }
    scripts = [
        ROOT / "protocol.md",
        ROOT / "projects.py",
        Path(__file__),
        Path(engine.__file__),
        *(
            ROOT.parent / "swarm_policy" / s
            for s in (
                "analyze.py",
                "train.py",
                "training.json",
                "projects.py",
                "followup.py",
            )
        ),
        ROOT.parent / "swarm_trials/run.py",
    ]
    return json.loads(
        json.dumps(
            {
                "plan": list(plan()),
                "projects": inputs,
                "versions": VERSIONS,
                "config": {a: engine.config(a) for a in engine.ARMS},
                "prompt": engine.PROMPT,
                "harness": digest(
                    json.dumps(engine.source_hashes(), sort_keys=True).encode()
                ),
                "runner": engine.tt.fingerprint(),
                "files": {
                    str(p.relative_to(ROOT.parent)): digest(p.read_bytes())
                    for p in scripts
                },
                "cap_usd": round(
                    len(list(plan())) * engine.config("solo")["max_cost_usd"], 6
                ),
            }
        )
    )


@contextmanager
def cohort():
    # The original trial runner resolves these globals at runtime. Isolate in one CLI process.
    with patch.multiple(engine, RUNS=RUNS, build=build, grade=grade):
        yield


async def generate(spec):
    slots = asyncio.Semaphore(2)
    cooldown = 0

    async def batch(jobs):
        nonlocal cooldown
        for job in jobs:
            while time.monotonic() < cooldown:
                await asyncio.sleep(cooldown - time.monotonic())
            row = await engine.trial(job, spec, slots)
            if row:
                problems = {p[2] for p in row["problems"]}
                if row["status"] == "exception" or problems.intersection(
                    {401, 402, 403, 404}
                ):
                    raise RuntimeError("Fatal trial failure")
                if problems.intersection({429, 503}):
                    cooldown = time.monotonic() + 45

    pending = [j for j in spec["plan"] if not engine.cell(*j).exists()]
    if pending:
        await batch(pending[:1])
        for rep in range(2):
            jobs = [j for j in pending[1:] if j[0] == rep]
            await asyncio.gather(batch(jobs[::2]), batch(jobs[1::2]))


def load_rows(spec):
    rows = []
    for job in spec["plan"]:
        row = json.loads(engine.cell(*job).read_bytes())
        cfg = spec["config"][row["arm"]]
        u = row["usage"]
        if (
            [row["rep"], row["case"], row["arm"]] != job
            or row["domain"] != spec["projects"][row["case"]]["domain"]
            or row["sha"] != digest(row["source"].encode())
            or u["model"] != MODEL
            or set(u["endpoints_used"]) - {"PrimeIntellect"}
            or max(row["admitted"], u["calls"])
            > cfg["orchestration"]["allocation"]["max_model_calls"]
            or u["tokens"] > cfg["max_total_tokens"]
            or u["cost"] > cfg["max_cost_usd"]
            or row["seconds"] > cfg["max_wall_seconds"]
        ):
            raise ValueError(f"Trial identity or resource mismatch {job}")
        rows.append(row)
    return rows


async def score(spec):
    rows = load_rows(spec)
    scores = []
    for row, job in zip(rows, spec["plan"], strict=True):
        result = await grade(row["case"], row["source"], False)
        accepted = result["ok"]
        scores.append(
            {
                "job": job,
                "accepted": accepted,
                "sha": row["sha"],
                "metrics": result.get("metrics"),
                "axioms": result.get("axioms"),
                "passed": accepted and row["status"] == "done" and row["public"],
            }
        )
        row.update(scores[-1])
    lock(ROOT / "scores.json", scores)
    blocked = {
        (r["case"], r["rep"])
        for r in rows
        if r["problems"] or r["usage"]["failed_requests"] or r["status"] == "exception"
    }
    result = {
        "primary": summarize(rows),
        "complete_blocks": summarize(
            [r for r in rows if (r["case"], r["rep"]) not in blocked]
        ),
        "sha256": {
            p.name: digest(p.read_bytes())
            for p in [
                ROOT / "manifest.json",
                ROOT / "scores.json",
                *(engine.cell(*j) for j in spec["plan"]),
            ]
        },
    }
    lock(ROOT / "summary.json", result)
    print(result["primary"]["tasks"])


async def main(live, check):
    spec = manifest()
    file = ROOT / "manifest.json"
    if (live or check) and not file.exists():
        raise ValueError("First run in manifest mode")
    lock(file, spec)
    print(
        "cells",
        len(spec["plan"]),
        "max USD",
        spec["cap_usd"],
        "design",
        digest(file.read_bytes()),
        flush=True,
    )
    with cohort():
        if live:
            RUNS.mkdir(exist_ok=True)
            await generate(spec)
        if check:
            await score(spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.live, args.score))
