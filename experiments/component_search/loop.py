"""Replay the closed loop on frozen contract replies. Never call a model."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace
from src.coding.obligations import digest
from src.coding.swarm_components import _parse, _references
from src.coding.swarm_graph import SwarmGraph
from src.security.integrity import inspect

from .evaluate import ROOT, check, freeze
from .projected import assemble, split
from .refresh import FOLDER, apply, inputs


async def replay(case, task, focus, source):
    pool = split(case, task)
    report = {}

    async def verify(label, files):
        sample = (
            task if label is None else task._replace(tests={label: task.tests[label]})
        )
        return await check(sample, assemble(files)) == len(sample.tests)

    async def propose(keys, keep):
        assert keys == (focus,)
        for k, h in keep.items():
            value = next(v for _, key, v in pool[k] if key == h)
            assert assemble(value).strip() in source
        reply = json.loads((FOLDER / f"{case}-contract.json").read_bytes())["reply"]
        code = apply(source, reply, focus)
        if not code:
            return None
        mod = _parse("", code)
        refs = sorted(
            (set(_references(mod.definitions[focus])) & task.tests.keys()) - {focus}
        )
        imports = "".join(f"from part_{k} import {k}\n" for k in refs)
        value = {f"part_{focus}.py": imports + "\n" + mod.lines[focus] + "\n"}
        return {focus: (0, digest(value), value)}

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        ws = Workspace(root, root / ".sea/coding/loop", {k: ["suite", k] for k in pool})
        try:
            graph = SwarmGraph(ws, {}, set(pool))
            result = await graph.refine(
                pool, verify, propose, limit=32, rounds=1, report=report
            )
        finally:
            ws._scratch.cleanup()
    report["winner"] = assemble(result[0]) if result else None
    return report


async def main():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    rows = {case: await replay(case, task, f, s) for case, task, f, s, _ in inputs()}
    freeze(ROOT / "loop-selection.json", rows)
    from .hidden import TESTS

    for case, task, _, _, _ in inputs():
        r = rows[case]
        source = r.pop("winner")
        r["ok"] = bool(source and await check(task, source, TESTS[case]) == 3)
        print(case, r["spent"], r["stop"], r["ok"])
    freeze(ROOT / "loop-scores.json", rows)


if __name__ == "__main__":
    asyncio.run(main())
