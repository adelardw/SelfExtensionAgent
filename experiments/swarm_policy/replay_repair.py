"""Replay a stored write through the real search and verification path. No inference."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.budget import budget_for
from src.coding.supervisor import _active
from src.coding.swarm_grounding import retain_first

from . import run
from .audit import extra_check, read
from .followup import lock

OUT = run.ROOT / "local_repair"


class Replay:
    """The driver can replay the archived write, check the result, and stop."""

    def __init__(self, path, source):
        self.steps = [
            {
                "action": "tool",
                "tool": "write",
                "args": {"path": path, "content": source},
            },
            {"action": "tool", "tool": "check", "args": {"name": "public"}},
            {"action": "finish", "summary": "Replayed local candidate."},
        ]
        self.calls = 0

    def usage(self):
        return {"calls": self.calls, "tokens": 0}

    async def __call__(self, messages, schema, effort):
        if _active.get() != "main" or self.calls >= len(self.steps):
            raise RuntimeError("No additional proposals in offline replay")
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        step = self.steps[self.calls]
        self.calls += 1
        return schema.model_validate(step)


async def replay(name, row, origin):
    case = row["case"]
    with TemporaryDirectory() as tmp, run.run_context.request_scope(name, "replay"):
        root = Path(tmp).resolve()
        p = run.build(root, case)
        run.hitl.set_work_mode("auto")

        def factory(*args):
            ws = run.Workspace(*args)
            ws.project = p
            return ws

        engine = run.CodingHarness(
            root,
            model=Replay(p.target, row["source"]),
            workspace_factory=factory,
            config=run.config("evolved"),
            system_prompt=run.PROMPT,
        )
        task = (
            p.goal
            + " Source reference: "
            + p.reference
            + ". Public interface tests in public.py. Create "
            + p.target
            + " and run check public. Only that file may change."
        )
        result = await engine.run(task, reasoning="auto", session_id="replay")
        source = (root / p.target).read_text()
        verdict = await run.grade(case, source, False)
        extra = await extra_check(case, source) if verdict["ok"] else False
        events = result["swarm_search"]
        passed = bool(
            extra
            and result["status"] == "done"
            and "public" in result["checks_passed"]
            and any(e.get("action") == "retain-first" for e in events)
            and any(e.get("replaced") for e in events)
        )
        return {
            "origin": origin.name + "/runs/" + name + ".json",
            "case": case,
            "archive_sha": row["sha"],
            "source": source,
            "sha": run.digest(source.encode()),
            "passed": passed,
            "trace": events,
            "extra": extra,
            "accepted": verdict["ok"],
            "status": result["status"],
        }


async def main():
    report = {"inspected": 0, "matches": [], "replayed": []}
    OUT.mkdir(exist_ok=True)
    for folder in (
        run.ROOT,
        *(run.ROOT / key for key in ("followup", "focus", "repair", "guided")),
    ):
        for name, row, score in read(folder):
            if row["domain"] != "swe" or score["passed"]:
                continue
            report["inspected"] += 1
            if not retain_first(row["source"]):
                continue
            report["matches"].append([folder.name, name])
            original = await run.grade(row["case"], row["source"], True)
            if original["ok"] or "AssertionError" not in original["output"]:
                continue
            item = await replay(name, row, folder)
            target = folder.name + "-" + name + ".json"
            lock(OUT / target, item)
            report["replayed"].append({"file": target, "passed": item["passed"]})
    lock(OUT / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(main())
