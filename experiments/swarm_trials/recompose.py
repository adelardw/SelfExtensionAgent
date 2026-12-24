"""Post-hoc archive search. Only public checks and static warnings enter selection."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.obligations import digest
from src.coding.swarm_evidence import python_risks
from src.coding.swarm_graph import SwarmGraph
from src.security.integrity import inspect

from . import chain

ROOT = Path(__file__).parent
SERIES = ("graph_chain", "graph_review", "graph_contract")


def pool(arm):
    candidates = {p.target: [] for p in chain.TASKS}
    origins = {}
    for run in SERIES:
        folder = ROOT / run
        for i, p in enumerate(chain.TASKS):
            path = folder / f"{arm}-{i}.json"
            if not path.exists():
                break
            row = json.loads(path.read_text())
            if not row["public"] or row["status"] != "done":
                break
            if row["hash"] != chain.digest(row["source"].encode()):
                raise ValueError("Artifact changed")
            value = {p.target: row["source"]}
            key = digest(value)
            risk = len(python_risks(row["source"], p.goal))
            origins.setdefault(key, str(path.relative_to(ROOT)))
            candidates[p.target].append((risk, key, value))
    return candidates, origins


async def select(arm):
    candidates, origins = pool(arm)
    names = list(candidates)
    steps = {
        name: {"inputs": names[max(0, i - 1) : i], "outputs": [name]}
        for i, name in enumerate(names)
    }
    checks = []

    async def verify(stage, files):
        levels = range(len(names)) if stage is None else [names.index(stage)]
        for level in levels:
            sources = [files[k] for k in names[: level + 1]]
            result = await chain.grade(level, sources, False)
            checks.append({"stage": stage, "level": level, "ok": result["ok"]})
            if not result["ok"]:
                return False
        return True

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ws = Workspace(
            root, root / ".sea/coding/assembly", {name: ["public"] for name in names}
        )
        try:
            graph = SwarmGraph(ws, {"swarm_steps": steps}, set(names))
            selected = await graph.compose(candidates, verify, limit=32)
        finally:
            ws._scratch.cleanup()
    return {
        "candidates": [len(rows) for rows in candidates.values()],
        "sources": [origins[selected[1][k]] for k in names] if selected else [],
        "checks": checks,
    }


async def main():
    if inspect()["status"] != "verified":
        raise ValueError("Integrity check failed")
    # Freeze all selections before invoking any hidden grader.
    chosen = {arm: await select(arm) for arm in chain.ARMS}
    for report in chosen.values():
        sources = []
        passed = []
        for i, origin in enumerate(report["sources"]):
            row = json.loads((ROOT / origin).read_text())
            if row["hash"] != chain.digest(row["source"].encode()):
                raise ValueError("Artifact changed")
            sources.append(row["source"])
            passed.append((await chain.grade(i, sources, True))["ok"])
        report["passed"] = passed
        report["complete"] = len(passed) == len(chain.TASKS) and all(passed)
    path = ROOT / "recomposed.json"
    result = {"arms": chosen, "script": chain.digest(Path(__file__).read_bytes())}
    print({k: (r["sources"], r["passed"]) for k, r in chosen.items()})
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError("Replay mismatch")
    else:
        chain.tt.save(path, result)


if __name__ == "__main__":
    asyncio.run(main())
