"""Mechanism test on fresh seeds, separate from the end-to-end trials."""

import argparse
import asyncio
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_validation import run
from src.harness.recursive import Recursive

HERE = Path(__file__).parent
PANEL = HERE / "panel"
SPECS = {
    "slot1": (2273, 2, 2, 0, 0.3),
    "slot2": (2281, 2, 3, 1, 0.5),
    "slot3": (2287, 2, 3, 0, 0.25),
    "slot4": (2293, 2, 4, 1, 0.45),
    "slot5": (2297, 2, 4, 0, 0.24),
    "slot6": (2309, 3, 3, 1, 0.4),
    "slot7": (2311, 2, 5, 1, 0.3),
    "slot8": (2333, 3, 6, 2, 0.25),
}
ARMS = ("single", "auto", "flow", "no_peer", "langchain", "deepagents")
branch = ContextVar("branch")
original = run.solve


def factory(*args, **config):
    if branch.get() == "no_peer":
        config["lattice"] = run.EdgeLattice(2)
    return Recursive(*args, **config, evidence_flow=branch.get() in {"flow", "no_peer"})


async def solve(meter, task, arm, events):
    token = branch.set(arm)
    try:
        mode = "auto" if arm in {"flow", "no_peer"} else arm
        return await original(meter, task, mode, events)
    finally:
        branch.reset(token)


@contextmanager
def protocol():
    files = [*run.FILES, Path("src/harness/evidence_flow.py"), Path(__file__)]
    with (
        patch.dict(run.SPECS, SPECS, clear=True),
        patch.multiple(run, ARMS=ARMS, solve=solve, Recursive=factory, FILES=files),
    ):
        yield


if __name__ == "__main__":
    os.environ.update(LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    with protocol():
        print(run.freeze(PANEL))
        if args.live:
            asyncio.run(run.main(PANEL, 5))
