"""Fixed-start comparison. No inference without --live. Only public checks during runs."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.recovery_cost import controlled as source
from experiments.recovery_cost.controlled import run

ROOT = Path(__file__).parent.resolve() / "trial"
ARMS = ("legacy", "isolated", "horizontal", "vertical", "both")
MODELS = run.MODELS[:2]
SHARDS = 4


def settings(arm, model):
    if arm not in ARMS or model not in MODELS:
        raise ValueError("unregistered assignment")
    return dict(source.pilot.settings("recursive", model), swarm_exchange=arm)


def compare(rows, other):
    results = {(r["case"], r["model"], r["arm"]): int(r["ok"]) for r in rows}
    if len(results) != len(rows) or set(results) != set(run.jobs()):
        raise ValueError("incomplete or duplicated assignments")
    diff = {
        (k, m): results[k, m, "both"] - results[k, m, other]
        for k in source.CASES
        for m in MODELS
    }
    tasks = {k: sum(diff[k, m] for m in MODELS) for k in source.CASES}
    return {
        "wins": list(diff.values()).count(1),
        "losses": list(diff.values()).count(-1),
        "by_task": tasks,
        "p": run.sign_test(list(tasks.values())),
    }


def study():
    stack = source.study()
    stack.enter_context(patch.object(run, "compare", compare))
    for k, v in (
        ("ROOT", ROOT),
        ("ARMS", ARMS),
        ("MODELS", MODELS),
        ("SHARDS", SHARDS),
        ("settings", settings),
    ):
        stack.enter_context(patch.object(run, k, v))
    return stack


def manifest():
    frozen = run.manifest()
    frozen["scripts"].update(
        {
            str(p.relative_to(ROOT.parents[1])): run.core.fingerprint(p.read_text())
            for p in (
                Path(__file__).resolve(),
                Path(source.__file__),
                Path(source.pilot.__file__),
                Path(source.pilot.full.__file__),
            )
        }
    )
    frozen["starts"] = {k: run.core.fingerprint(source.draft(k)) for k in source.CASES}
    frozen["criterion"] = (
        "Exploratory paired pilot on reused failures. Compare both vs legacy; factorial differences H and V vs disabled, grouped by task. No significance or transfer claim."
    )
    frozen["protocol"] = (
        "Fixed owner write per file debited to call limit. No repeated assignments. Grade only after all jobs. Count all failures."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        plan = ROOT / "manifest.json"
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for name, case in source.CASES.items():
                check = await run.grade(case, source.draft(name))
                if (
                    check["ok"]
                    or "AssertionError" not in check["output"]
                    or check.get("timed_out")
                ):
                    raise ValueError(f"Invalid starting failure {name}")
            run.core.freeze(plan, manifest())
            return
        if not plan.exists():
            raise ValueError("prepare first")
        run.core.freeze(plan, manifest())
        if args == ["score"]:
            for name, model, arm in run.jobs():
                r = json.loads(run.path(name, model, arm).read_text())
                if (r["case"], r["model"], r["arm"]) != (name, model, arm):
                    raise ValueError("wrong assignment")
            await run.score()
            return
        if args == ["live", "--live"]:

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.swarm_exchange.run",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(SHARDS)))):
                raise ValueError("incomplete shard")
            return
        if (
            len(args) != 2
            or args[1] != "--live"
            or args[0] not in map(str, range(SHARDS))
        ):
            raise ValueError("expected live --live or score")
        for job in list(run.jobs())[int(args[0]) :: SHARDS]:
            with patch.object(run, "Model", source.fixed_model(job[0])):
                await run.attempt(*job)


if __name__ == "__main__":
    asyncio.run(main())
