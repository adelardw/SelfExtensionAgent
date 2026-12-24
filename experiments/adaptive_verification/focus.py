"""Second prospectively frozen replay on the same 43 files after a failed iteration."""

import asyncio
from pathlib import Path
from unittest.mock import patch

from . import run

ROOT = run.ROOT / "focused"


def inventory():
    hashes = run.core.source_hashes().copy()
    hashes["src/harness/crosscheck.py"] = run.retry.digest(
        (ROOT / "original/crosscheck.snapshot").read_text()
    )
    return hashes


def protocol(items):
    trial = run.protocol(items)
    archive = run.read(run.ROOT / "manifest.json")
    previous = {**trial, "sources": run.core.fingerprint(inventory())}
    run.demand(run.core.fingerprint(previous) == run.core.fingerprint(archive), "drift")
    return {
        **trial,
        "previous": run.core.fingerprint(previous),
        "focus": run.retry.digest(Path(__file__).read_text()),
    }


async def main():
    with (
        patch.object(run.retry, "ROOT", ROOT),
        patch.object(run.retry, "protocol", protocol),
    ):
        await run.retry.main()


if __name__ == "__main__":
    asyncio.run(main())
