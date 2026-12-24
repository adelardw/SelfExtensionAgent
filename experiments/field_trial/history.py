"""Regrade past data only. Reconstruct the inventory that predates the field trial."""

import asyncio
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from experiments.practical import audit, followup, run
from experiments.swarm_holdout.archive import before


def challenge_hashes(hashes):
    result = before(hashes)
    for name in (
        "src/coding/native_tools.py",
        "src/coding/harness.py",
        "src/harness/swarm_evidence.py",
    ):
        source = (
            Path(__file__).parent / "challenge_src" / (Path(name).stem + ".snapshot")
        )
        result[name] = sha256(source.read_bytes()).hexdigest()
    return result


def revision_hashes(hashes):
    result = challenge_hashes(hashes)
    for name in (
        "src/coding/cli.py",
        "src/coding/harness.py",
        "src/harness/swarm_evidence.py",
    ):
        source = Path(__file__).parent / "revision" / (Path(name).stem + ".snapshot")
        result[name] = sha256(source.read_bytes()).hexdigest()
    return result


def field_hashes(hashes):
    result = revision_hashes(hashes)
    for name in (
        "src/coding/harness.py",
        "src/coding/swarm_search.py",
        "src/harness/swarm_evidence.py",
    ):
        source = Path(__file__).parent / "frozen" / (Path(name).stem + ".snapshot")
        result[name] = sha256(source.read_bytes()).hexdigest()
    return result


def prior(hashes):
    result = revision_hashes(hashes)
    result.pop("src/harness/swarm_evidence.py")
    for name in ("src/coding/harness.py", "src/coding/swarm_search.py"):
        source = Path(__file__).parent / "before" / (Path(name).stem + ".snapshot")
        result[name] = sha256(source.read_bytes()).hexdigest()
    return result


async def main():
    if run.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    hashes = prior(run.source_hashes())
    with (
        patch.object(run, "source_hashes", lambda: hashes),
        patch("sys.argv", ["followup", "score"]),
    ):
        await audit.audit()
        await followup.main()


async def archived_field():
    from . import repair, repair_followup, replicate, screened

    if run.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    hashes = revision_hashes(run.source_hashes())
    with (
        patch.object(run, "source_hashes", lambda: hashes),
        patch("sys.argv", ["archived", "score"]),
    ):
        await replicate.main()
        await repair.main()
    hashes = challenge_hashes(run.source_hashes())
    with (
        patch.object(run, "source_hashes", lambda: hashes),
        patch("sys.argv", ["archived", "score"]),
    ):
        await repair_followup.main()
    hashes = before(run.source_hashes())
    with (
        patch.object(run, "source_hashes", lambda: hashes),
        patch("sys.argv", ["archived", "score"]),
    ):
        await screened.main()


if __name__ == "__main__":
    asyncio.run(archived_field() if sys.argv[1:] == ["field"] else main())
