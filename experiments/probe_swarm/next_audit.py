"""Regrade the locked second pilot using the archived contract inventory."""

import asyncio
from hashlib import sha256
from unittest.mock import patch

from . import recovery, run
from .next import run as follow


def archived():
    from experiments.collective.audit.previous import previous as before_collective

    hashes = before_collective(run.source_hashes())
    hashes.pop("src/harness/inquiry.py", None)
    hashes["src/coding/swarm_search.py"] = sha256(
        (run.ROOT.parent / "inquiry/pilot-search.snapshot").read_bytes()
    ).hexdigest()
    hashes["src/harness/contracts.py"] = sha256(
        (run.ROOT / "next-contracts.snapshot").read_bytes()
    ).hexdigest()
    return hashes


async def main():
    hashes = archived()
    with patch.object(run, "source_hashes", lambda: hashes):
        await follow.main("score", False)
    with patch.object(recovery, "source_hashes", lambda: hashes):
        await recovery.main()


if __name__ == "__main__":
    asyncio.run(main())
