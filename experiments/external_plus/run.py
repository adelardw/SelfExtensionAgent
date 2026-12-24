"""Paired EvalPlus subset with one visible example and offline grading only."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.recovery_cost import run as pilot
from experiments.recovery_cost.run import run
from .cases import SOURCES, split

BLOCK = "diagnosis"
CASES = split(BLOCK)
ROOT = Path(__file__).resolve().parent / BLOCK
MODELS = run.MODELS[:2]
ARMS = ("solo", "no_verify", "recursive")


def settings(arm, model):
    cfg = pilot.settings("recursive", model)
    cfg.update(swarm_joint=True, swarm_verification=arm != "no_verify")
    if arm == "solo":
        cfg.update(swarm_search="off", max_delegates=0)
        cfg.pop("swarm_policy")
        cfg["orchestration"]["max_nodes"] = 1
    elif arm not in ARMS:
        raise ValueError("unknown arm")
    return cfg


def study():
    stack = pilot.study()
    for key, value in (
        ("ROOT", ROOT),
        ("CASES", CASES),
        ("ARMS", ARMS),
        ("MODELS", MODELS),
        ("SHARDS", 6),
        ("settings", settings),
    ):
        stack.enter_context(patch.object(run, key, value))
    return stack


def manifest():
    frozen = pilot.manifest()
    for filename in ("cases.py", "run.py"):
        frozen["scripts"]["external_plus/" + filename] = run.core.fingerprint(
            Path(__file__).with_name(filename).read_text()
        )
    frozen.update(
        external=SOURCES,
        block=BLOCK,
        preview="One public assert. All remaining base and extended inputs. Strict Python equality. Two frozen models. Only swarm_verification differs for the recursive pair.",
        criterion="Exploratory. No pooling with confirmation. Sign test over task clusters summed across models p<0.05/3 and strictly positive per dataset and model vs each baseline. No retries.",
    )
    return frozen


async def preflight():
    from .cases import ranked

    for dataset in SOURCES:
        for score, _, r in ranked(dataset):
            key = r["task_id"].replace("/", "_")
            if key not in CASES:
                continue
            c = CASES[key]
            receipt = await run.grade(
                c, {"solution.py": r["prompt"] + r["canonical_solution"]}, True
            )
            print(
                key,
                -score,
                len(r["plus_input"]),
                receipt["ok"],
                receipt["output"][-200:] if not receipt["ok"] else "",
                flush=True,
            )
            if not receipt["ok"]:
                raise RuntimeError("reference failed")


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            await preflight()
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                compile(c.public + "\n" + c.independent, "tests", "exec")
            run.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").exists():
            raise ValueError("prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await run.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("explicit --live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.external_plus.run",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(run.SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: run.SHARDS]:
                await run.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
