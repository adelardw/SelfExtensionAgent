"""Feed exact failed or misleading archived proposals through today's real harness."""

import asyncio
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import run as t
from .replay import drafts


class Replay:
    """No provider, no retries, no new edits beyond the recorded proposal."""

    def __init__(self, body):
        self.body = body
        self.n = 0

    async def __call__(self, messages, schema, effort):
        self.n += 1
        if self.n == 1:
            return schema(content=self.body)
        return schema.model_validate({"action": "finish", "summary": "Check recorded."})

    def usage(self):
        return {"calls": self.n, "tokens": 0}


async def check(name, file, index, enabled):
    c = t.CASES[name]
    row = json.loads(file.read_text())
    _, _, broken, _ = c.parts()
    candidate = (
        drafts(broken)[index] if name == "adjusted" else row["answer"].rstrip("\n")
    )
    previews = [e for e in row["events"] if e["kind"] == "preview"]
    with TemporaryDirectory() as d:
        folder = Path(d).resolve() / "release"
        runtime = folder.parent / "runtime"
        runtime.mkdir()
        if c.domain == "ml":
            t.repair.copy_deps(runtime)
        shutil.copytree(t.sources.tree(c.repo), folder)
        (folder / c.suite).unlink()
        left, _, _, right = c.parts()
        target = folder / c.target
        target.write_text(left + broken + right)
        source = left + candidate + "\n" + right
        if hashlib.sha256(source.encode()).hexdigest() != previews[index]["digest"]:
            raise ValueError("proposal drift")

        def factory(*args):
            ws = t.repair.Lab(*args)
            ws.runtime = runtime
            ws.project = c
            ws.activity = Counter()
            return ws

        t.repair.core.hitl.set_work_mode("auto")
        engine = t.repair.core.CodingHarness(
            folder,
            model=Replay(candidate),
            config=t.settings("recursive" if enabled else "previous", row["model"]),
            workspace_factory=factory,
        )
        r = await engine.run(c.goal(), session_id="solve", reasoning="auto")
        events = r["swarm_search"]
        preview = next(e for e in events if e["kind"] == "preview")
        if (
            preview["digest"] != previews[index]["digest"]
            or preview["ok"] != previews[index]["ok"]
        ):
            raise ValueError("preview mismatch")
        result = t.repair.piece(c, target.read_text())
        full = await t.grade(c, result, runtime, True)
        return {
            "case": name,
            "source_actor": previews[index]["actor"],
            "feedback": enabled,
            "digest": preview["digest"],
            "first_pass": preview["ok"],
            "done": r["status"] == "done",
            "changed": result != broken,
            "full": full["ok"],
            "risk": any(e["kind"] == "repair-risk" for e in events),
            "withheld": any(
                "withheld positive memory credit" in msg for msg in r["warnings"]
            ),
            "ablations": [
                e["passed"] for e in events if e["kind"] == "repair-ablation"
            ],
        }


async def main():
    with t.study():
        return [
            await check(name, file, i, enabled)
            for name, file, i in (
                (
                    "adjusted",
                    t.ROOT.parent / "diagnostics/adjusted-0-recursive.json",
                    0,
                ),
                (
                    "adjusted",
                    t.ROOT.parent / "diagnostics/adjusted-0-recursive.json",
                    1,
                ),
                ("longest", t.ROOT / "longest-0-recursive.json", 1),
            )
            for enabled in (False, True)
        ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
