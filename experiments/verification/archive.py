"""Regrade only, with the recorded inventory of the previous release."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


def before(hashes):
    original = Path(__file__).parent / "original"
    from experiments.crosscheck.archive import before as previous

    result = previous(hashes)
    for name, digest in json.loads((original / "changes.json").read_bytes()).items():
        body = (original / (Path(name).stem + ".snapshot")).read_bytes()
        if sha256(body).hexdigest() != digest:
            raise ValueError(f"Unexpected snapshot for {name}")
        result[name] = digest
    result.pop("src/harness/verification.py", None)
    return result


async def score():
    from experiments.repair_routing import replay, run

    core = run.pilot.core
    if core.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    recorded = before(core.source_hashes())
    with (
        patch.object(core, "source_hashes", lambda: recorded),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await run.main()
        await replay.main()


if __name__ == "__main__":
    asyncio.run(score())
