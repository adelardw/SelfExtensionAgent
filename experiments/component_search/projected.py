"""Exploratory function-level replay using the production multi-file search."""

import asyncio
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.obligations import digest
from src.coding.swarm_components import _parse, _references
from src.coding.swarm_graph import SwarmGraph
from src.security.integrity import inspect

from .evaluate import ROOT, TASKS, check, drafts, freeze


def split(case, task):
    # Synthetic import declarations encode dependencies. The grader removes exactly
    # these declarations and assembles the original function texts as one module.
    pool = {name: [] for name in task.tests}
    for i, source in enumerate(drafts(case)):
        mod = _parse(str(i), source)
        if not mod or mod.imports or mod.definitions.keys() != task.tests.keys():
            continue
        for name, fn in mod.definitions.items():
            refs = sorted((set(_references(fn)) & task.tests.keys()) - {name})
            imports = "".join(f"from part_{k} import {k}\n" for k in refs)
            value = {f"part_{name}.py": imports + "\n" + mod.lines[name] + "\n"}
            pool[name].append((0, digest(value), value))
    return pool


def assemble(files):
    return "\n".join(
        files[k].split("\n\n", 1)[1] if files[k].startswith("from ") else files[k][1:]
        for k in sorted(files)
    )


async def solve(case, task, limit):
    pool = split(case, task)
    stats = {}
    failures = Counter()

    async def verify(label, files):
        sample = (
            task if label is None else task._replace(tests={label: task.tests[label]})
        )
        n = await check(sample, assemble(files))
        if n < len(sample.tests):
            failures[label or "final"] += 1
            return False
        return True

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ws = Workspace(
            root, root / ".sea/coding/projected", {k: ["suite", k] for k in pool}
        )
        try:
            g = SwarmGraph(ws, {}, set(pool))
            result = await g.compose(pool, verify, limit=limit, report=stats)
        finally:
            ws._scratch.cleanup()
    stats["failures"] = dict(failures)
    stats["source"] = assemble(result[0]) if result else None
    return stats


async def main():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    rows = {case: await solve(case, task, 256) for case, task in TASKS.items()}
    freeze(ROOT / "projected-selection.json", rows)
    from .hidden import TESTS

    for case, r in rows.items():
        src = r.pop("source")
        r["ok"] = bool(src and await check(TASKS[case], src, TESTS[case]) == 3)
        print(
            case,
            r["stop"],
            r["checks"],
            r["plans"],
            r["ok"],
            r.get("repair", {}).get("refresh"),
            r["failures"],
            flush=True,
        )
    freeze(ROOT / "projected.json", rows)


if __name__ == "__main__":
    asyncio.run(main())
