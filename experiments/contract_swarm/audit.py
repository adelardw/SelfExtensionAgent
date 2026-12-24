"""Regrade the frozen first series after the two adapter changes, without any API calls."""

import asyncio
from hashlib import sha256
from unittest.mock import patch

from . import run, score


def archived():
    root = run.ROOT
    manifest = run.read(root / "manifest.json")
    from experiments.collective.audit.previous import previous as before_collective

    hashes = before_collective(run.source_hashes())
    hashes.pop("src/harness/inquiry.py", None)
    hashes.pop("src/harness/probes.py", None)
    if run.inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    for path, snapshot in (
        ("src/harness/contracts.py", "v1.snapshot"),
        ("src/coding/swarm_search.py", "v1-search.snapshot"),
    ):
        hashes[path] = sha256((root / snapshot).read_bytes()).hexdigest()
    if run.fingerprint(hashes) != manifest["core"]:
        raise RuntimeError("archive")
    for path, h in manifest["files"].items():
        if run.fingerprint((root.parents[1] / path).read_text()) != h:
            raise RuntimeError(path)
    if any(run.version(k) != v for k, v in run.VERSIONS.items()):
        raise RuntimeError("dependencies")
    tasks = {k: run.contract(k) for k in run.CASES}
    if tasks != manifest["tasks"]:
        raise RuntimeError("contract")
    return tasks


if __name__ == "__main__":
    with patch.object(score, "design", archived):
        asyncio.run(score.score())
