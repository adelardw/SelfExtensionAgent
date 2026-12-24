"""Information allocation study. Four arms and no retries."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime import audit as previous
from experiments.collective_runtime import controls
from experiments.stress_policy.run import original, run
from experiments.stress_policy.run import settings as baseline

from .tasks import CASES, CONTROL

BASE = Path(__file__).parent.resolve()
ROOT = BASE / "runs"
SHARDS = 5


def settings(arm, model):
    config = baseline("recursive" if arm == "previous" else arm, model)
    if arm == "recursive":
        config["swarm_information"] = True
    return config


def manifest():
    frozen = original()
    for path in (
        Path(__file__),
        BASE / "tasks.py",
        BASE.parent / "stress_policy/run.py",
    ):
        frozen["files"][str(path.relative_to(BASE.parent))] = run.core.fingerprint(
            path.read_text()
        )
    frozen["tasks"] = {key: run.core.fingerprint(vars(c)) for key, c in CASES.items()}
    frozen["contrast"] = (
        "previous = recursive with stress. recursive = previous + information. All attempts, no retries or pooling."
    )
    frozen["secondary"] = (
        "Report public false accepts, active interventions, cost, availability, model and domain deltas. Cluster by task."
    )
    frozen["shards"] = SHARDS
    return frozen


@contextmanager
def study():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "SHARDS", SHARDS),
        patch.object(run, "CASES", CASES),
        patch.object(controls, "CONTROL", CONTROL),
        patch.object(run, "settings", settings),
        patch.object(run, "manifest", manifest),
    ):
        yield


def audit():
    def panel(_later, _active):
        run.demand(
            run.core.fingerprint(manifest())
            == run.core.fingerprint(run.read(ROOT / "manifest.json")),
            "holdout drift",
        )
        return ROOT, CASES

    with study(), patch.object(previous, "panel", panel):
        return previous.audit()


async def main():
    if sys.argv[1:] == ["audit"]:
        print(json.dumps(audit(), indent=2))
        return
    with study():
        if sys.argv[1:2] != ["live"]:
            await run.main()
            return
        run.demand(sys.argv[1:] == ["live", "--live"], "explicit live gate required")
        run.demand((ROOT / "manifest.json").is_file(), "prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.uncertainty.run",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
