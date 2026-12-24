"""Replay the same first answers on real excerpts. Verify complete modules compile."""

import asyncio
import json
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

from src.harness.body_edit import region
from src.harness.failure_feedback import Feedback
from src.harness.swarm_evidence import focus_body

from . import run, score, snapshots


async def replay(folder, root):
    rows = []
    for model in run.cloud.MODELS:
        for k, c in run.CASES.items():
            source = (snapshots.tree(c.repo) / c.path).read_text()
            fragment = focus_body(
                "FILE " + c.path + " (EOF)\n" + source, "Fix " + c.name, c.path
            )
            chunk = region(c.path, fragment)
            assert chunk and source.count(chunk.old) == 1
            first = score.read(folder / f"{model}-{k}-body-prefix.json")["calls"][0]
            text = first["body"]
            old = dedent(text.removeprefix(chunk.prefix))
            # The previous compact proposal path removed an exact header only.
            # A remaining def would be nested inside the function on insertion.
            baseline = await run.grade(root, c, old, hidden=True)
            after = {}
            for compact in (True, False):
                search = SimpleNamespace(
                    old=chunk.old,
                    record=lambda *a, **kw: None,
                    joint=SimpleNamespace(compact=compact),
                )
                new = Feedback(search, chunk).normalize("worker", text)
                after[compact] = new
            assert after[True] == after[False]
            new = after[True]
            if new:
                chunk.validate({"old": chunk.old, "path": c.path, "new": new})
                module = source.replace(chunk.old, new, 1)
                compile(module, c.path, "exec")
                bad = await run.grade(root, c, dedent(new), hidden=True)
            else:
                bad = {"scope": "invalid or unchanged"}
            if "ProcessFailure" in set(baseline.values()) | set(bad.values()):
                raise RuntimeError(k)
            row = {
                "model": model,
                "task": k,
                "prior": not baseline,
                "now": not bad,
                "wrapped": text.startswith("def "),
                "compiled": bool(new),
                "same_in_both_modes": True,
            }
            print(row, flush=True)
            rows.append(row)
    (folder / "reapply.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    with run.runtime() as root:
        asyncio.run(replay(Path("data/release_replay/a"), root))
