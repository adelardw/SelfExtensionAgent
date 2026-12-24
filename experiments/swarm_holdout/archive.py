"""Reconstruct the source inventory solely for scoring previously frozen runs."""

import json
from hashlib import sha256
from pathlib import Path


def _restore(hashes, tag):
    original = Path(__file__).parent / tag
    result = hashes.copy()
    for name, digest in json.loads((original / "changes.json").read_bytes()).items():
        source = original / (Path(name).stem + ".snapshot")
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected snapshot for {name}")
        result[name] = digest
    return result


def checked(hashes):
    from experiments.repair_routing.archive import before as before_routing
    return _restore(before_routing(hashes), "checked")


def frozen(hashes):
    return _restore(checked(hashes), "frozen")


def before(hashes):
    result = _restore(frozen(hashes), "original")
    for module in ("receipt", "relations", "marginal"):
        result.pop(f"src/harness/{module}.py")
    return result


async def score():
    import sys
    from unittest.mock import patch

    from . import recheck, run, transfer

    if run.core.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    hashes = frozen(run.core.source_hashes())
    # No live action in this path.
    with (
        patch.object(run.core, "source_hashes", lambda: hashes),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await run.main()
        await transfer.main()
    hashes = checked(run.core.source_hashes())
    with (
        patch.object(run.core, "source_hashes", lambda: hashes),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await recheck.main()
    from experiments.repair_routing.archive import before as before_routing
    from . import validation
    hashes = before_routing(run.core.source_hashes())
    with (
        patch.object(run.core, "source_hashes", lambda: hashes),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await validation.main()


if __name__ == "__main__":
    import asyncio

    asyncio.run(score())
