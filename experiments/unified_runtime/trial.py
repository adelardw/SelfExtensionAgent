"""Small 2x2 mechanism check. Frozen tasks, one model slot per run, no retries."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.compact_policy import queue, quota, run, score

HERE = Path(__file__).parent
OUTPUT = HERE / "runs"
SEED = "unified-check-v1"
SIZE = 4


def settings(model, arm, auto):
    cfg = run.settings(model, arm)
    cfg.update(swarm_unified=True, swarm_auto_check=auto)
    return cfg


def manifest(tasks, discarded):
    spec = run.manifest(tasks, {}, discarded)
    spec["seed"] = SEED
    spec["protocol"] = (
        "Exploratory paired 2x2. Strict completion by task and model, "
        "false done, calls, cost. No policy selection or retries."
    )
    spec["scripts"].update(
        {
            p.name: run.fingerprint(p.read_text())
            for p in [Path(__file__), Path(score.__file__)]
        }
    )
    spec["settings"] = [
        {a: settings(m, a, auto) for a in run.ARMS}
        for auto in [False, True]
        for m in range(2)
    ]
    base = spec["jobs"]
    spec["jobs"] = []
    for i, job in enumerate(base):
        for auto in (i % 2, 1 - i % 2):
            spec["jobs"].append([auto, *job[1:]])
    return json.loads(json.dumps(spec))


async def freeze():
    if OUTPUT.exists():
        raise ValueError("Already prepared")
    pool = run.cases()
    prior = set()
    for folder in (run.OUTPUT, queue.OUTPUT, quota.OUTPUT):
        old = run.load(folder / "manifest.json")
        prior.update(old["tasks"])
        prior.update(old["discarded"])
    chosen, discarded = [], {}
    for n, used in run.task_pool():
        eligible = [
            k
            for k, (dataset, r) in pool.items()
            if n == dataset
            and k not in prior
            and int(k.split("_")[1]) not in used
            and not r["atol"]
            and len(r["plus_input"]) >= 50
            and run.example(r)
        ]
        keep = []
        for k in sorted(eligible, key=lambda k: run.fingerprint([SEED, k])):
            case = run.make_case(*pool[k])
            row = pool[k][1]
            if (
                len(case.goal().encode()) > 6000
                or len(case.independent.encode()) > 800000
            ):
                discarded[k] = "size"
                continue
            if not (
                await run.grade(
                    case,
                    {"solution.py": row["prompt"] + row["canonical_solution"]},
                    True,
                )
            )["ok"]:
                discarded[k] = "reference"
                continue
            keep.append(k)
            if len(keep) == SIZE:
                break
        if len(keep) != SIZE:
            raise ValueError("Insufficient tasks")
        chosen.append(keep)
    spec = manifest(
        [k for group in zip(*chosen, strict=True) for k in group], discarded
    )
    OUTPUT.mkdir()
    run.save(OUTPUT / "manifest.json", spec)
    print("prepared", len(spec["tasks"]), len(spec["jobs"]), len(discarded))


def frozen():
    spec = run.load(OUTPUT / "manifest.json")
    if manifest(list(spec["tasks"]), spec["discarded"]) != spec:
        raise ValueError("Trial drift")
    return spec


async def live():
    from contextvars import ContextVar

    spec = frozen()
    pool = run.cases()
    job_id = ContextVar("job")
    condition = ContextVar("automatic")
    sem = asyncio.Semaphore(3)
    blocked = asyncio.Event()

    class Instrumented(run.CodingHarness):
        async def run(self, *args, **kwargs):
            result = await super().run(*args, **kwargs)
            events = result.get("swarm_runtime", {}).get("events", [])
            run.save(
                OUTPUT / (job_id.get() + ".metrics"),
                {
                    "checks": [e for e in events if e["action"] == "check"],
                    "scope": result["completion"].get("verification_scope"),
                    "hierarchy": result.get("swarm_runtime", {}).get("hierarchy"),
                },
            )
            return result

    async def execute(job):
        async with sem:
            out = run.path(job)
            if blocked.is_set() or out.exists() or out.with_suffix(".started").exists():
                return
            condition.set(job[0])
            job_id.set(out.stem)
            await run.attempt(job, run.make_case(*pool[job[1]]))
            row = run.load(out)
            if any(p[2] in (401, 402, 403, 429) for p in row["problems"]):
                blocked.set()

    def cfg(m, a):
        return spec["settings"][condition.get() * 2 + m][a]

    with (
        patch.object(run, "OUTPUT", OUTPUT),
        patch.object(run, "settings", cfg),
        patch.object(run, "CodingHarness", Instrumented),
    ):
        await asyncio.gather(*(execute(j) for j in spec["jobs"]))
    if blocked.is_set():
        print("Provider admission stopped")


async def report():
    spec = frozen()
    result = {}
    for auto in (0, 1):
        chosen = dict(
            spec,
            settings=spec["settings"][2 * auto : 2 * auto + 2],
            jobs=[j for j in spec["jobs"] if j[0] == auto],
        )
        group = await score.score(chosen, OUTPUT)
        for row in group["rows"]:
            job = [auto, row["case"], run.MODELS.index(row["model"]), row["arm"]]
            metrics = OUTPUT / run.path(job).with_suffix(".metrics").name
            row["auto_checks"] = (
                sum(e["reason"] == "automatic" for e in run.load(metrics)["checks"])
                if metrics.exists()
                else None
            )
        result[str(auto)] = group
        print("auto", auto, group["overall"])
    run.save(HERE / "report.json", result)


if __name__ == "__main__":
    asyncio.run({"freeze": freeze, "live": live, "report": report}[sys.argv[1]]())
