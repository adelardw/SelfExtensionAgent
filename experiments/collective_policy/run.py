"""Fresh release experiment. No state transferred between arms or tasks."""

import asyncio
import fcntl
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.continual import run as v
from src.security.integrity import require_integrity

from . import tasks

ROOT = Path(__file__).parent.resolve() / "trial"
ARMS = ("base", "send", "hold", "recursive")
MODELS = v.MODELS
SHARDS = 4
original = v.manifest


def settings(arm, model):
    config = v.source.settings("recursive", model)
    config.update(swarm_continual="session", swarm_edge_lattice=True)
    if arm != "base":
        config["swarm_collective"] = "adaptive" if arm == "recursive" else arm
    return config


def jobs(i):
    # Precommit the order of the four treatments within each task and model.
    for model in MODELS:
        arms = list(ARMS)
        random.Random(f"collective-v1/{model}/{i}").shuffle(arms)
        for arm in arms:
            yield list(tasks.CASES)[i], model, arm


def manifest():
    m = original()
    m["scripts"]["collective_policy/run.py"] = v.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = (
        "Exploratory. Same caps on every assignment. Adaptive versus prior Swarm. Matched send versus hold ITT across all nine tasks per model, including failures and absent offers. One realization. No cross-task history or retry."
    )
    return m


@contextmanager
def study():
    with (
        patch.multiple(
            v, DATA=ROOT, ARMS=ARMS, tasks=tasks, settings=settings, manifest=manifest
        ),
        v.study(),
        patch.object(v.r.repair.run, "jobs", jobs),
    ):
        yield


async def execute(args):
    with study():
        path = ROOT / "manifest.json"
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            await v.r.repair.controls()
            v.core.freeze(path, manifest())
            return
        if v.load(path) != json.loads(json.dumps(manifest())):
            raise ValueError("protocol drift")
        if args == ["score"]:
            await v.r.repair.score()
            return
        require_integrity()
        if args == ["live", "--live"]:
            with (ROOT / "live.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                processes = [
                    await asyncio.create_subprocess_exec(
                        sys.executable, "-u", "-m", __spec__.name, str(i), "--live"
                    )
                    for i in range(SHARDS)
                ]
                if any(await asyncio.gather(*(p.wait() for p in processes))):
                    raise RuntimeError("incomplete trial")
            return
        if (
            len(args) != 2
            or args[0] not in map(str, range(SHARDS))
            or args[1] != "--live"
        ):
            raise ValueError("prepare, live --live, score")
        order = [j for i in range(len(tasks.CASES)) for j in jobs(i)]
        for job in order[int(args[0]) :: SHARDS]:
            await v.r.repair.live(*job)


if __name__ == "__main__":
    asyncio.run(execute(sys.argv[1:]))
