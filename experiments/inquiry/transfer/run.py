"""New paired block. No paid resampling of the independent screen."""

import argparse
import asyncio
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from src.harness.inquiry import interfaces

from .. import run, score
from .projects import CASES, ML, PROOFS, SEEDS, base, fixtures

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent


async def grade(name, source, public=True):
    r = await base.grade(name, source, public)
    if name not in PROOFS:
        bad, _ = interfaces(
            source, base.SWE[name][2] if name in base.SWE else ML[name][3]
        )
        if bad:
            return {
                "ok": False,
                "label": "interface",
                "output": "Preserve declared parameter names: " + ", ".join(bad),
            }
    return r


def design():
    if (
        not __debug__
        or run.inspect()["status"] != "verified"
        or any(run.version(k) != v for k, v in run.VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    files = [
        *ROOT.glob("*.py"),
        ROOT / "protocol.md",
        PILOT / "run.py",
        PILOT / "score.py",
        PILOT / "protocol.md",
        Path(base.__file__),
        Path(run.engine.__file__),
        Path(run.engine.base.__file__),
        Path(run.suite.__file__),
        Path(run.suite.evaluate.__file__),
        PILOT.parent / "recursive_swarm/run.py",
        PILOT.parent / "swarm_policy/projects.py",
        *(PILOT.parent / r[0] for r in PROOFS.values()),
    ]
    tasks = {k: run.contract(k) for k in CASES}
    run.engine.freeze(
        ROOT / "manifest.json",
        {
            "tasks": tasks,
            "configs": run.MODELS,
            "arms": run.ARMS,
            "limit": run.LIMIT,
            "public": run.CHECKS,
            "splits": SEEDS,
            "data": ML,
            "versions": run.VERSIONS,
            "core": run.fingerprint(run.source_hashes()),
            "files": {
                str(p.relative_to(PILOT.parents[1])): run.fingerprint(p.read_text())
                for p in files
            },
            "screens": {m: run.read(PILOT / m / "screen.json") for m in run.MODELS},
        },
    )
    return tasks


@contextmanager
def context():
    shared = {"ROOT": ROOT, "CASES": CASES, "grade": grade, "design": design}
    with (
        fixtures(),
        patch.multiple(run, **shared, PROOFS=PROOFS),
        patch.multiple(score, **shared),
    ):
        yield


async def main(model, live):
    with context():
        design()
        if model == "score":
            assert not live
            return await score.score()
        folder = ROOT / model
        folder.mkdir(exist_ok=True)
        for row in run.read(PILOT / model / "screen.json"):
            name = row["ref"] + ".json"
            run.engine.freeze(folder / name, run.read(PILOT / model / name))
        await run.main(model, live)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=[*run.MODELS, "score"])
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    asyncio.run(main(args.model, args.live))
