"""Retrospective multi-module replay with inferred edges in the same project sandbox."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_trials import recompose as old
from src.coding.harness import Workspace
from src.coding.swarm_graph import SwarmGraph
from src.security.integrity import inspect

from .evaluate import ROOT, freeze


async def choose(arm):
    candidates, origins = old.pool(arm)
    names = list(candidates)
    if not all(candidates.values()):
        return {"stop": "incomplete", "sources": []}
    stats = {}

    async def verify(label, files):
        for i, k in enumerate(names):
            if label is not None and label != k:
                continue
            sources = [files[p] for p in names[: i + 1]]
            if not (await old.chain.grade(i, sources, False))["ok"]:
                return False
        return True

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ws = Workspace(
            root, root / ".sea/coding/assembly", {n: ["public"] for n in names}
        )
        try:
            graph = SwarmGraph(ws, {}, set(names))
            winner = await graph.compose(candidates, verify, limit=32, report=stats)
        finally:
            ws._scratch.cleanup()
    stats["sources"] = [origins[winner[1][k]] for k in names] if winner else []
    return stats


async def main():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    results = {arm: await choose(arm) for arm in old.chain.ARMS}
    freeze(ROOT / "archive-selection.json", results)
    for arm, report in results.items():
        sources = []
        tests = []
        for i, file in enumerate(report["sources"]):
            row = json.loads((old.ROOT / file).read_bytes())
            assert old.chain.digest(row["source"].encode()) == row["hash"]
            sources.append(row["source"])
            tests.append((await old.chain.grade(i, sources, True))["ok"])
        report["passed"] = tests
        print(arm, report["stop"], tests, report.get("checks"))
    freeze(ROOT / "archive-scores.json", results)


if __name__ == "__main__":
    asyncio.run(main())
