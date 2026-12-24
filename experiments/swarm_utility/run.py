"""Prospective workspaces. Only --live contacts the provider."""

import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_paper import experiment as pilot
from experiments.swarm_policy.followup import lock
from experiments.swarm_space.run import config

from .projects import CASES, ROOT, VERSIONS, fixtures, suite

engine = pilot.engine
ARMS = ("solo", "feedback", "utility")
RUNS = ROOT / "runs"


def build(root, case):
    p = suite.build(root, case)
    if (root / p.target).exists():
        raise ValueError("Existing solution")
    return p


def design():
    if engine.inspect()["status"] != "verified" or any(
        version(k) != v for k, v in VERSIONS.items()
    ):
        raise RuntimeError("Integrity or dependency mismatch")
    projects = {}
    for case in CASES:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p = build(root, case)
            projects[case] = {
                "domain": p.domain,
                "goal": p.goal,
                "target": p.target,
                "reference": p.reference,
                "inputs": pilot.fingerprint(root),
            }
    plan = []
    for rep in range(2):
        for i, case in enumerate(CASES):
            order = ARMS[i % 3 :] + ARMS[: i % 3]
            for arm in reversed(order) if rep else order:
                plan.append([rep, case, arm])
    scripts = [
        ROOT / n
        for n in ("protocol.md", "run.py", "projects.py", "implementation.patch")
    ]
    scripts += [
        ROOT.parent / n
        for n in (
            "project_compare/projects.py",
            "project_compare/evaluate.py",
            "project_compare/run.py",
            "swarm_paper/experiment.py",
            "swarm_paper/projects.py",
            "swarm_policy/projects.py",
            "swarm_policy/run.py",
            "swarm_policy/followup.py",
            "swarm_trials/run.py",
            "swarm_space/run.py",
            "tool_transfer/run.py",
        )
    ]
    return {
        "projects": projects,
        "plan": plan,
        "config": {a: config(a) for a in ARMS},
        "versions": VERSIONS,
        "prompt": engine.PROMPT,
        "cap_usd": round(len(plan) * config("solo")["max_cost_usd"], 6),
        "harness": digest(json.dumps(engine.source_hashes(), sort_keys=True).encode()),
        "files": {
            str(p.relative_to(ROOT.parent)): digest(p.read_bytes()) for p in scripts
        },
    }


class Lab(engine.Workspace):
    count = 0

    async def preview_candidate(self, *args, **kwargs):
        self.count += 1
        return await super().preview_candidate(*args, **kwargs)


class Trial(engine.CodingHarness):
    async def run(self, *args, **kwargs):
        result = await super().run(*args, **kwargs)
        result.setdefault("swarm_search", []).append(
            {"kind": "accounting", "checks": self.workspace.count}
        )
        return result


async def generate(spec):
    slots = asyncio.Semaphore(4)
    for rep in range(2):
        jobs = asyncio.Queue()
        for job in spec["plan"]:
            if job[0] == rep and not engine.cell(*job).exists():
                jobs.put_nowait(job)

        async def batch(jobs):
            while not jobs.empty():
                row = await engine.trial(jobs.get_nowait(), spec, slots)
                if row["status"] == "exception" or any(
                    p[2] in (401, 402, 403, 404, 429, 503) for p in row["problems"]
                ):
                    raise RuntimeError("Interrupted by trial error")

        results = await asyncio.gather(
            *(batch(jobs) for _ in range(4)), return_exceptions=True
        )
        for r in results:
            if isinstance(r, BaseException):
                raise r


async def main(live, score):
    with (
        fixtures(),
        patch.multiple(
            engine,
            RUNS=RUNS,
            build=build,
            grade=suite.grade,
            Workspace=Lab,
            CodingHarness=Trial,
        ),
    ):
        spec = design()
        path = ROOT / "manifest.json"
        if (live or score) and not path.exists():
            raise ValueError("Freeze the design first")
        lock(path, spec)
        print(digest(path.read_bytes()), len(spec["plan"]), spec["cap_usd"], flush=True)
        if live:
            RUNS.mkdir(exist_ok=True)
            await generate(spec)
        if live or score:
            paths = [engine.cell(*job) for job in spec["plan"]]
            lock(
                ROOT / "committed.json", {p.name: digest(p.read_bytes()) for p in paths}
            )
        if score:
            results = []
            for job, p in zip(spec["plan"], paths, strict=True):
                row = json.loads(p.read_bytes())
                if (
                    job != [row["rep"], row["case"], row["arm"]]
                    or digest(row["source"].encode()) != row["sha"]
                ):
                    raise ValueError("Inconsistent row")
                verdict = await suite.grade(row["case"], row["source"], False)
                results.append(
                    {
                        "job": job,
                        "sha": row["sha"],
                        "accepted": verdict["ok"],
                        "passed": verdict["ok"]
                        and row["public"]
                        and row["status"] == "done",
                        "metrics": verdict.get("metrics"),
                        "axioms": verdict.get("axioms"),
                    }
                )
            lock(ROOT / "scores.json", results)
            for a in ARMS:
                print(a, sum(r["passed"] for r in results if r["job"][2] == a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    asyncio.run(main(**vars(parser.parse_args())))
