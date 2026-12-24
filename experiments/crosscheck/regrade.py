"""Recompute the archived extra-retry experiment without invoking a provider."""

import asyncio
import sys
from unittest.mock import patch

from . import recovery, retry
from .audit import core, demand, read


async def main():
    demand(core.inspect()["status"] == "verified", "integrity")
    inventory = core.source_hashes().copy()
    file = retry.run.ROOT / "original/recovery.snapshot"
    inventory["src/harness/crosscheck.py"] = retry.digest(file.read_text())
    original = retry.protocol

    def archived(items):
        data = original(items)
        data["sources"] = core.fingerprint(inventory)
        return data

    def compare(path, data):
        demand(core.fingerprint(read(path)) == core.fingerprint(data), path.name)

    with (
        patch.object(retry, "protocol", archived),
        patch.object(sys, "argv", ["recovery", "score"]),
        patch.object(core, "freeze", compare),
    ):
        await recovery.main()


if __name__ == "__main__":
    asyncio.run(main())
