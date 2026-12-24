"""Frozen same-model comparison. Only the stress switch changes relative to previous."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime import controls, run

from .controls import CONTROL
from .tasks import CASES

BASE = Path(__file__).parent.resolve()
ROOT = BASE / "runs"
original = run.manifest
baseline = run.settings


def settings(arm, model):
    config = baseline("recursive" if arm == "previous" else arm, model)
    if arm == "recursive":
        config["swarm_stress"] = True
    return config


def manifest():
    data = original()
    for path in ("run.py", "tasks.py", "controls.py"):
        data["files"]["stress_policy/" + path] = run.core.fingerprint(
            (BASE / path).read_text()
        )
    data["contrast"] = (
        "previous = prior recursive with catalogue and adaptive checks. recursive = previous + swarm_stress. Include all errors. No retries."
    )
    data["secondary"] = (
        "Report Python-only deltas, public false accepts, paired wins/losses, usage, checks and executed methods. No claims of universal superiority."
    )
    return data


@contextmanager
def study():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "CASES", CASES),
        patch.object(controls, "CONTROL", CONTROL),
        patch.object(run, "settings", settings),
        patch.object(run, "manifest", manifest),
    ):
        yield


async def main():
    with study():
        if sys.argv[1:2] != ["live"]:
            await run.main()
            return
        run.demand(sys.argv[1:] == ["live", "--live"], "explicit live gate required")
        run.demand((ROOT / "manifest.json").is_file(), "prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.stress_policy.run", str(i), "--live"
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
