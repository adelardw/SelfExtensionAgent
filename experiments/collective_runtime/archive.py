"""Regrade the previous catalogue ablation. The only possible operation is offline scoring."""

from unittest.mock import patch
import asyncio
import sys
from experiments.methods import ablation
from experiments.methods.archive import mesh_version


async def main():
    core = ablation.core
    active = core.source_hashes()
    with (
        patch.object(core, "source_hashes", return_value=mesh_version(active)),
        patch.object(sys, "argv", ["archive", "score"]),
    ):
        await ablation.main()
    if core.source_hashes() != active:
        raise RuntimeError("runtime changed during grading")


if __name__ == "__main__":
    asyncio.run(main())
