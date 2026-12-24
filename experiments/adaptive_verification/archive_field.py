"""Reproduce the two public replays and first field run after the delivery gate fix."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import field, focus, run

ROOT = Path(__file__).parent.resolve()
core = run.core


def before(actual):
    from experiments.methods.archive import before as restore

    archived = restore(actual)
    for name in (
        "src/coding/harness.py",
        "src/coding/swarm_graph.py",
        "src/coding/swarm_search.py",
        "src/harness/action_policy.py",
        "src/harness/crosscheck.py",
    ):
        source = field.ROOT / "original" / (Path(name).stem + ".snapshot")
        archived[name] = run.retry.digest(source.read_text())
    run.demand(
        core.fingerprint(archived)
        == run.read(field.ROOT / "manifest.json")["sources"],
        "field version mismatch",
    )
    return archived


async def rescore():
    run.demand(core.inspect()["status"] == "verified", "integrity")
    historical = before(core.source_hashes())

    def compare(path, data):
        run.demand(core.fingerprint(run.read(path)) == core.fingerprint(data), path.name)

    with (
        patch.object(core, "source_hashes", return_value=historical),
        patch.object(core, "freeze", compare),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await field.main()
        await focus.main()
        with patch.object(core, "source_hashes", return_value=focus.inventory()):
            await run.main()


if __name__ == "__main__":
    asyncio.run(rescore())
