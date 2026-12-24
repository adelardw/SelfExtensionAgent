"""Post-hoc integration check only. Four known proof statements and fresh model calls."""

import argparse
import asyncio
from contextlib import contextmanager
from unittest.mock import patch

from . import projects
from . import run as base
from .revision import projects as other
from .revision.run import Trial

ROOT = projects.ROOT / "marker"
PROOFS = projects.PROOFS | other.PROOFS
original = base.design


@contextmanager
def fixtures():
    with patch.object(projects, "PROOFS", PROOFS), projects.fixtures():
        yield


def design():
    with patch.object(base, "ROOT", projects.ROOT):
        spec = original()
    for path in (
        projects.ROOT / "marker.patch",
        projects.ROOT / "check_marker.py",
        other.ROOT / "projects.py",
        other.ROOT / "run.py",
    ):
        spec["files"][str(path.relative_to(projects.ROOT.parent))] = base.digest(
            path.read_bytes()
        )
    spec["plan"] = [job for job in spec["plan"] if job[0] == 0]
    spec["cap_usd"] = len(spec["plan"]) * 0.006
    spec["purpose"] = (
        "post hoc regression on four already observed Lean tasks, one trial each"
    )
    return spec


async def generate(spec):
    slots = asyncio.Semaphore(2)

    async def batch(jobs):
        for job in jobs:
            await base.engine.trial(job, spec, slots)

    await asyncio.gather(batch(spec["plan"][::2]), batch(spec["plan"][1::2]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    ROOT.mkdir(exist_ok=True)
    with patch.multiple(
        base,
        ROOT=ROOT,
        RUNS=ROOT / "runs",
        CASES=tuple(PROOFS),
        fixtures=fixtures,
        Trial=Trial,
        design=design,
        generate=generate,
    ):
        asyncio.run(base.main(**vars(parser.parse_args())))
