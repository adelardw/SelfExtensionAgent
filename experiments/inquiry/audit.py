"""Regrade only. Preserve the pre-fix manifest and all original scores."""

import asyncio
from hashlib import sha256
from unittest.mock import patch

from . import run, score


def archived():
    from experiments.collective.audit.previous import previous as before_collective

    hashes = before_collective(run.source_hashes())
    for path in (
        "src/coding/swarm_search.py",
        "src/harness/inquiry.py",
        "src/harness/contracts.py",
    ):
        stem = path.split("/")[-1].removeprefix("swarm_").removesuffix(".py")
        hashes[path] = sha256(
            (run.ROOT / f"pilot-{stem}.snapshot").read_bytes()
        ).hexdigest()
    with patch.object(run, "source_hashes", lambda: hashes):
        return run.design()


if __name__ == "__main__":
    with run.fixtures(), patch.object(score, "design", archived):
        asyncio.run(score.score())
