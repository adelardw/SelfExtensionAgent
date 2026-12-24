"""Reconstruct the archived source inventory only for offline result audits."""

import asyncio
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


def previous(hashes):
    from experiments.practical.archive import before

    inventory = before(hashes)
    inventory.pop("src/harness/collective.py", None)
    for path in (
        "src/coding/swarm_search.py",
        "src/harness/contracts.py",
        "src/harness/recursive.py",
    ):
        snapshot = (
            Path(__file__).resolve().parents[1]
            / "original"
            / (Path(path).stem + ".snapshot")
        )
        inventory[path] = sha256(snapshot.read_bytes()).hexdigest()
    return inventory


if __name__ == "__main__":
    from experiments.inquiry.transfer import run

    hashes = previous(run.run.source_hashes())
    with patch.object(run.run, "source_hashes", lambda: hashes):
        asyncio.run(run.main("score", False))
