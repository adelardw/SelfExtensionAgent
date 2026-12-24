"""Reproduce the previous fixed-input experiment or repeat it with recovery enabled."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import retry
from .audit import core, demand, read

ROOT = retry.run.ROOT / "recovery"


def previous():
    inventory = core.source_hashes().copy()
    file = retry.run.ROOT / "original/retry.snapshot"
    inventory["src/harness/crosscheck.py"] = retry.digest(file.read_text())
    return core.fingerprint(inventory)


async def main():
    # Keep the older runner and frozen manifest byte-identical.
    old = retry.protocol
    archived = sys.argv[1:] == ["rescore"]
    backup = retry.ROOT
    demand(previous() == read(backup / "manifest.json")["sources"], "snapshot")

    def protocol(items):
        data = old(items)
        if archived:
            data["sources"] = previous()
        else:
            data["scripts"]["recovery.py"] = retry.digest(Path(__file__).read_text())
        return data

    with patch.object(retry, "protocol", protocol):
        if archived:
            with patch.object(sys, "argv", ["recovery", "score"]):
                await retry.main()
        else:
            with patch.object(retry, "ROOT", ROOT):
                await retry.main()


if __name__ == "__main__":
    asyncio.run(main())
