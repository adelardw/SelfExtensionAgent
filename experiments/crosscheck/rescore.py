"""Regrade the frozen pilot without running inference or rewriting its artifacts."""

import asyncio
import sys
from unittest.mock import patch

from . import audit, run

core = audit.core


async def rescore():
    audit.demand(core.inspect()["status"] == "verified", "integrity")
    inventory = core.source_hashes().copy()
    spec = audit.read(run.ROOT / "manifest.json")
    inventory["src/harness/crosscheck.py"] = run.crosscheck.fingerprint(
        (run.ROOT / "original/pilot.snapshot").read_text()
    )
    audit.demand(core.fingerprint(inventory) == spec["sources"], "historical inventory")
    # Only use the reconstructed inventory in the archived manifest.
    protocol = run.protocol

    def historical():
        current = protocol()
        current["sources"] = core.fingerprint(inventory)
        return current

    def compare(path, data):
        audit.demand(
            core.fingerprint(audit.read(path)) == core.fingerprint(data), path.name
        )

    with (
        patch.object(run, "protocol", historical),
        patch.object(sys, "argv", ["rescore", "score"]),
        patch.object(core, "freeze", compare),
    ):
        await run.main()
        await audit.replay()
    print("Reproduced pilot scores and original drafts")


if __name__ == "__main__":
    asyncio.run(rescore())
