"""Regrade the previous contract follow-up against its pinned code inventory."""

import asyncio
from hashlib import sha256
from unittest.mock import patch

from experiments.contract_swarm.revised import run, score

from .run import ROOT, source_hashes


def previous():
    from experiments.collective.audit.previous import previous as before_collective

    files = before_collective(source_hashes())
    files.pop("src/harness/inquiry.py", None)
    files.pop("src/harness/probes.py")
    for path, snapshot in (
        ("src/coding/swarm_search.py", "before-search.snapshot"),
        ("src/harness/contracts.py", "before-contracts.snapshot"),
    ):
        files[path] = sha256((ROOT / snapshot).read_bytes()).hexdigest()
    return files


if __name__ == "__main__":
    with patch.object(run, "source_hashes", previous):
        asyncio.run(score.main())
