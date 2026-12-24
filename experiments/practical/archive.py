"""Regrade only, with the frozen pilot inventory. No live inference."""

import asyncio
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


def before(hashes):
    from experiments.field_trial.history import revision_hashes

    result = revision_hashes(hashes)
    result.pop("src/harness/swarm_evidence.py", None)
    result.pop("src/harness/partitions.py", None)
    result.pop("src/harness/obligations.py", None)
    base = Path(__file__).parent / "original"
    for k in (
        "src/harness/contracts.py",
        "src/harness/probes.py",
        "src/coding/harness.py",
        "src/coding/swarm_search.py",
    ):
        result[k] = sha256(
            (base / (Path(k).stem + ".snapshot")).read_bytes()
        ).hexdigest()
    return result


if __name__ == "__main__":
    from experiments.collective import run

    hashes = before(run.source_hashes())
    with patch.object(run, "source_hashes", lambda: hashes):
        asyncio.run(run.main("score", False))
