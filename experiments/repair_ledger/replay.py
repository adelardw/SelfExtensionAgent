"""Inject an invalid final turn after replaying identical saved edits. No provider."""

import asyncio
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.failure_feedback.integration import Replay

from . import run as t


class FailFinish(Replay):
    async def __call__(self, messages, schema, effort):
        if self.n:
            self.n += 1
            raise ValueError("Invalid final action (injected)")
        return await super().__call__(messages, schema, effort)


async def replay(stem, enabled):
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
        model = FailFinish(row["answer"].rstrip("\n"))
        engine = t.repair.core.CodingHarness(
            folder,
            model=model,
            config={**t.settings("recursive", row["model"]), "check_receipt": enabled},
            workspace_factory=factory,
        )
        result = await engine.run(c.goal(), session_id="solve", reasoning="auto")
        piece = t.repair.piece(c, target.read_text())
        if piece != row["answer"]:
            raise ValueError(f"{stem} edited source drift, status {result['status']}")
        full = await t.grade(c, piece, runtime, True)
        return {
            "stem": stem,
            "allow_receipt": enabled,
            "calls": model.n,
            "digest": hashlib.sha256(piece.encode()).hexdigest(),
            "public": "public" in engine.workspace.passed,
            "full": full["ok"],
            "status": result["status"],
            "receipt": result["completion"]["check_receipt"],
            "overflow_test_failure": not full["ok"]
            and "test_int_overflow_mutual_info_fowlkes_mallows_score" in full["output"],
        }


async def main():
    with t.study():
        return [
            await replay(stem, flag)
            for stem in (
                "period-1-solo",
                "pairwise-1-solo",
                "pairwise-1-previous",
                "pairwise-1-recursive",
            )
            for flag in (False, True)
        ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
