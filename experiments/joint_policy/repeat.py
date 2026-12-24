"""Repeat the identical tasks after clarifying unavailable optional evidence."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import run as pilot
from .run import CASES, run

ROOT = Path(__file__).parent.resolve() / "repeat_runs"


def study():
    stack = pilot.study()
    stack.enter_context(patch.object(run, "ROOT", ROOT))
    return stack


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["joint_policy/repeat.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["preview"] = (
        "Repeat on the same tasks after clarifying a missing reference. Same contrast. No pooling with the first study."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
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
                    "experiments.joint_policy.repeat",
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
