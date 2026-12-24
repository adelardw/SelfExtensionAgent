"""Grade old responses offline against the exact manifests. Never start a live job."""

import asyncio
import sys
from unittest.mock import patch

from experiments.crosscheck import regrade, rescore, retry
from experiments.crosscheck.audit import core, demand, read

from .archive import before


async def main():
    demand(core.inspect()["status"] == "verified", "integrity")
    inventory = before(core.source_hashes())
    manifest = read(retry.ROOT / "manifest.json")
    demand(core.fingerprint(inventory) == manifest["sources"], "historical source")

    def compare(path, data):
        demand(core.fingerprint(read(path)) == core.fingerprint(data), path.name)

    with (
        patch.object(core, "source_hashes", return_value=inventory),
        patch.object(core, "freeze", compare),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await rescore.rescore()
        await retry.main()
        await regrade.main()


if __name__ == "__main__":
    asyncio.run(main())
