"""Inject an invalid final turn after replaying identical saved edits. No provider."""

import asyncio
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.failure_feedback.integration import Replay
from experiments.repair_ledger import run as t
from experiments.repair_ledger.scale import COMMON, END, SCALE
from src.coding.native_tools import compile_tools, decode_call


class FailFinish(Replay):
    async def __call__(self, messages, schema, effort):
        if self.n:
            self.n += 1
            return decode_call({}, compile_tools(schema))
        return await super().__call__(messages, schema, effort)


async def sizes(case, body, runtime):
    head = t.prior._driver.split("if library=='networkx':\n nx.algorithms.")[0]
    driver = (
        head.replace("adjusted_rand_score", "fowlkes_mallows_score")
        + COMMON
        + SCALE
        + END
    )
    with patch.object(t.base, "DRIVER", driver):
        run = await t.base.grade(case, body, runtime, True)
    (result,) = [
        json.loads(line[6:])
        for line in run["output"].splitlines()
        if line.startswith("SIZES ")
    ]
    if bool(result) == run["ok"]:
        raise ValueError("invalid scale check")
    return result


async def replay(stem, enabled, inject=True):
    row = json.loads((t.ROOT / (stem + ".json")).read_text())
    c = t.CASES[row["case"]]
    with TemporaryDirectory() as d:
        folder = Path(d).resolve() / "release"
        runtime = folder.parent / "runtime"
        runtime.mkdir()
        if c.domain == "ml":
            t.repair.copy_deps(runtime)
        shutil.copytree(t.sources.tree(c.repo), folder)
        (folder / c.suite).unlink()
        left, _, broken, right = c.parts()
        target = folder / c.target
        target.write_text(left + broken + right)

        def factory(*args):
            ws = t.repair.Lab(*args)
            ws.runtime = runtime
            ws.project = c
            ws.activity = Counter()
            return ws

        t.repair.core.hitl.set_work_mode("auto")
        model = (FailFinish if inject else Replay)(row["answer"].rstrip("\n"))
        engine = t.repair.core.CodingHarness(
            folder,
            model=model,
            config={
                **t.settings("recursive", row["model"]),
                "swarm_checked_finish": enabled,
                "swarm_range_guard": enabled,
            },
            workspace_factory=factory,
        )
        result = await engine.run(c.goal(), session_id="solve", reasoning="auto")
        piece = t.repair.piece(c, target.read_text())
        widened = any(
            e["kind"] == "repair-widen" and e["passed"] for e in result["swarm_search"]
        )
        if (piece != row["answer"]) != widened:
            raise ValueError("Unexpected change to archived proposal")
        full = await t.grade(c, piece, runtime, True)
        return {
            "stem": stem,
            "enabled": enabled,
            "invalid_final": inject,
            "calls": model.n,
            "input": hashlib.sha256(row["answer"].encode()).hexdigest(),
            "output": hashlib.sha256(piece.encode()).hexdigest(),
            "public": "public" in engine.workspace.passed,
            "full": full["ok"],
            "status": result["status"],
            "stop": result["completion"]["state"],
            "recovered": result["completion"]["recovered_finish"],
            "widened": widened,
            "failed_sizes": await sizes(c, piece, runtime)
            if stem == "pairwise-1-recursive"
            else None,
        }


async def main():
    with t.study():
        return [
            await replay(stem, flag, inject)
            for stem in (
                "period-1-solo",
                "pairwise-1-solo",
                "pairwise-1-previous",
                "pairwise-1-recursive",
            )
            for inject in ((True, False) if stem == "pairwise-1-recursive" else (True,))
            for flag in (False, True)
        ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
