"""Offline diagnostic only. Replay body once, then always omit the final call."""

import asyncio
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.checked_finish.replay import FailFinish

from . import run as r


def digest(body):
    return hashlib.sha256(body.encode()).hexdigest()


async def replay(name, model_id, arm, body, enabled):
    c = r.CASES[name]
    with TemporaryDirectory() as d:
        folder = Path(d).resolve() / "release"
        runtime = folder.parent / "runtime"
        runtime.mkdir()
        if c.domain == "ml":
            r.repair.copy_deps(runtime)
        shutil.copytree(r.sources.tree(c.repo), folder)
        (folder / c.suite).unlink()
        left, _, broken, right = c.parts()
        target = folder / c.target
        target.write_text(left + broken + right)

        def factory(*args):
            ws = r.repair.Lab(*args)
            ws.runtime = runtime
            ws.project = c
            ws.activity = Counter()
            return ws

        r.field.core.hitl.set_work_mode("auto")
        model = FailFinish(body.rstrip("\n"))
        engine = r.field.core.CodingHarness(
            folder,
            model=model,
            config={**r.settings(arm, model_id), "check_receipt": enabled},
            workspace_factory=factory,
        )
        result = await engine.run(c.goal(), session_id="solve", reasoning="auto")
        actual = r.repair.piece(c, target.read_text())
        full = await r.grade(c, actual, runtime, True)
        return {
            "enabled": enabled,
            "attempts": model.n,
            "receipt": result["completion"]["check_receipt"],
            "status": result["status"],
            "public": "public" in engine.workspace.passed,
            "full": full["ok"],
            "input": digest(body),
            "output": digest(actual),
        }


async def main():
    report = {}
    with r.study():
        for name, c in r.CASES.items():
            if c.domain == "lean":
                continue
            _, _, broken, _ = c.parts()
            items = [(name + "-unchanged", r.MODELS[1], "recursive", broken)]
            for model in r.MODELS:
                for arm in r.ARMS:
                    path = r.repair.path_for(name, model, arm)
                    row = json.loads(path.read_text())
                    if row["stop"] == "invalid_model_output" and row["public"]:
                        items.append((path.stem, model, arm, row["answer"]))
            for case, m, a, text in items:
                rows = [await replay(name, m, a, text, on) for on in (False, True)]
                if any(
                    x["receipt"] and (not x["public"] or x["output"] != x["input"])
                    for x in rows
                ):
                    raise ValueError("Unverified or changed replay")
                report[case] = rows
                print(case, [x["status"] for x in rows], rows[1]["full"], flush=True)
    r.field.core.freeze(r.ROOT.parent / "replay.json", report)


if __name__ == "__main__":
    asyncio.run(main())
