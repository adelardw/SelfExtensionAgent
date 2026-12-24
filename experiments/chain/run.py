"""Freeze a paired single-slot ablation before requesting any worker answers."""

import asyncio
import sys
from pathlib import Path

from experiments.control.run import base
from experiments.control.run import config as previous
from experiments.control.run import manifest as prior_manifest

from .tasks import CASES

HERE = Path(__file__).parent.resolve()
base.CASES = CASES
base.ROOT = HERE / "trial"
base.ARMS = ("prior", "serial", "chain")


def config(case, model, arm):
    return dict(
        previous(case, model, "control"),
        swarm_chain=arm != "prior",
        swarm_sequential_peer=arm in ("chain", "shared"),
    )


def manifest():
    row = prior_manifest()
    row["script_chain"] = base.fingerprint(Path(__file__).read_text())
    row["protocol"] = (
        "Exploratory seeded four-module repairs with a scripted owner and live workers. "
        "Prior disables chain changes. Serial enables the new checks, recovery and "
        "early exit but withholds within-pair evidence. Chain adds that evidence. "
        "One block per model/project. No retries or exclusions. Primary: done AND "
        "hidden pass AND within caps AND no errors. Secondary: tokens and deliveries. "
        "A tie on quality is not superiority. No inference across domains."
    )
    return row


base.config, base.manifest = config, manifest
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    asyncio.run(base.main(sys.argv[1:]))
