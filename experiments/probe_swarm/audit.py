"""Regrade the frozen pilot. Never run or resample the historical allocation."""

import asyncio
from hashlib import sha256
from unittest.mock import patch

from . import run, score


def archived():
    from experiments.collective.audit.previous import previous as before_collective

    hashes = before_collective(run.source_hashes())
    hashes.pop("src/harness/inquiry.py", None)
    hashes["src/coding/swarm_search.py"] = sha256(
        (run.ROOT.parent / "inquiry/pilot-search.snapshot").read_bytes()
    ).hexdigest()
    hashes["src/harness/contracts.py"] = sha256(
        (run.ROOT / "primary-contracts.snapshot").read_bytes()
    ).hexdigest()
    with patch.object(run, "source_hashes", lambda: hashes):
        return run.design()


if __name__ == "__main__":
    with patch.object(score, "design", archived):
        asyncio.run(score.score())
