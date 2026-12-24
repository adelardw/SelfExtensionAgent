"""Reselect all eligible ML forks from the new runtime; never reuse an invalid seed."""

import argparse
import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import fork, ml_runtime, run, score
from .report import evaluate, load_job, load_replays, read, summarize
from .run import HERE, F, core

ROOT = HERE / "ml-forks"


def plan():
    if ml_runtime.plan() != read(ml_runtime.ROOT / "plan.json"):
        raise ValueError("ML mismatch")
    seeds = []
    for c, m, a in ml_runtime.ORDER:
        if a != "single":
            continue
        row = read(ml_runtime.ROOT / run.name_for(c, m, a).name)
        p = next((x for x in row["previews"] if x["actor"] == "main"), None)
        if p and p["ok"] is False:
            seeds.append([c, m, p["candidate"], row["initial"]])
    return {
        "script": F(Path(__file__).read_text()),
        "parent": F(ml_runtime.plan()),
        "fork": F([fork.plan(m) for m in (0, 1)]),
        "rule": "Same as fork, replace every ML pair using only the corrected ML trajectories, retain all other pairs.",
        "seeds": seeds,
        "jobs": [
            [c, m, run.ARMS[(i + j + m) % 2]]
            for i, (c, m, _, _) in enumerate(seeds)
            for j in (0, 1)
        ],
    }


async def launch(spec):
    for idx, (c, m, a) in enumerate(spec["jobs"]):
        if (ROOT / f"{c}-{m}-{a}.state.json").exists():
            continue
        p = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "experiments.decision_trial.repair_ml",
            "one",
            str(idx),
        )
        if await p.wait():
            raise RuntimeError("interrupted")


def rows(spec):
    initial = {r["case"]: r["initial"] for r in score.read_all()}
    result = [r for r in load_replays(initial) if r["domain"] != "ml"]
    states = {}
    for job in spec["jobs"]:
        c, m, a = job
        r = load_job(ROOT, job, initial)
        state = read(ROOT / f"{c}-{m}-{a}.state.json")
        key = next(k for case, n, k, _ in spec["seeds"] if c == case and m == n)
        if (
            state != states.setdefault((c, m), state)
            or state["draft"] != key
            or state["budget"]["accounted"]
        ):
            raise ValueError("fork mismatch")
        if next(p for p in r["previews"] if p["actor"] == "main") != {
            "actor": "main",
            "after_request": 0,
            "candidate": key,
            "ok": False,
        }:
            raise ValueError("invalid seed")
        result.append(r)
    return result


async def audit(spec):
    result = rows(spec)
    checks = read(HERE / "report.json")["repair_checks"] | await evaluate(
        [r for r in result if r["domain"] == "ml"], True
    )
    data = summarize(result, checks, True)
    data["checks"] = {c: checks[c] for c in {r["case"] for r in result}}
    print(data["all"])
    core.freeze(ROOT / "score.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "live", "one", "score"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    file = ROOT / "plan.json"
    spec = plan()
    if args.action == "freeze":
        ROOT.mkdir(exist_ok=True)
        core.freeze(file, spec)
        print(spec["jobs"])
    elif read(file) != spec:
        raise ValueError("mismatch")
    elif args.action == "score":
        asyncio.run(audit(spec))
    elif args.action == "live":
        asyncio.run(launch(spec))
    else:
        job = spec["jobs"][args.index]
        pairs = {"seeds": [[c, k, i] for c, m, k, i in spec["seeds"] if job[1] == m]}
        with (
            patch.object(run, "RUNS", ml_runtime.ROOT),
            patch.object(run, "Lab", ml_runtime.WithDeps),
        ):
            asyncio.run(fork.execute(job, pairs, ROOT))
