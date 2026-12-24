"""Fresh tasks, distinct checks for compact generation and for refutation."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import run as pilot
from .cases import split
from .run import run

BLOCK = "confirmation"
CASES = split(BLOCK)
ROOT = Path(__file__).resolve().parent / BLOCK
ARMS = ("solo", "previous", "compact", "recursive")


def settings(arm, model):
    if arm not in ARMS:
        raise ValueError(arm)
    return {
        **pilot.settings("solo" if arm == "solo" else "recursive", model),
        "swarm_compact": arm in ("compact", "recursive"),
        "swarm_refute": arm == "recursive",
    }


def study():
    stack = pilot.study()
    stack.enter_context(patch.object(pilot, "CASES", CASES))
    for k, v in (
        ("ROOT", ROOT),
        ("ARMS", ARMS),
        ("CASES", CASES),
        ("settings", settings),
        ("SHARDS", 5),
    ):
        stack.enter_context(patch.object(run, k, v))
    return stack


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["external_plus/confirm.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen.update(
        block=BLOCK,
        preview="Disjoint alternating ranks. Previous vs compact changes only generation instructions. Compact vs recursive changes only blind examples and conditional contender. No retries.",
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            await pilot.preflight()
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
                    "experiments.external_plus.confirm",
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
