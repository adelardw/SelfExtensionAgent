"""Measure delivery failures with independent synthetic files. Never store model text."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.project_compare import evaluate

from .run import MODELS, ROOT, Model, core, settings

FOLDER = ROOT / "auxiliary"
TASK = """Create labels.py in this project. Implement def tags(rows) returning a new list of all distinct lowercase labels from rows of comma-separated strings. Trim each field, ignore blank labels, preserve first appearance. Rows can be an iterator. No side effects. Include docstrings. Public tests in public.py. Only labels.py can change. Run check public, then finish."""
CHECK = """import sys,os
sys.path.insert(0,os.getcwd())
from labels import tags
assert tags(iter([' A, b ', 'B, c,', ',,a']))==['a','b','c']
assert tags([])==[]
"""


class DiagnosticModel(Model):
    async def _request(self, messages, schema, effort, *, output_cap=None):
        def event(kind, data=None):
            if kind == "response":
                calls = data["tool_calls"]
                self.observed.append(
                    {
                        "finish": data["finish_reason"],
                        "text_length": len(data["content"]),
                        "calls": [c["name"][:40] for c in calls],
                    }
                )

        self.on_event = event
        try:
            return await super()._request(
                messages, schema, effort, output_cap=output_cap
            )
        except ValueError as exc:
            self.observed.append(
                {
                    "error": str(exc).split(":")[0][:70]
                    if type(exc) == ValueError
                    else type(exc).__name__
                }
            )
            raise


class Check(core.lab.ProjectLab):
    async def snapshot_check(self, name, network=False):
        target = self.root / self.project.target
        if not target.is_file():
            return {"ok": False, "output": "Missing file"}
        with TemporaryDirectory() as d:
            folder = Path(d)
            source = target.read_text()
            error = evaluate.validate(self.project, source)
            if error:
                return {"ok": False, "output": error}
            (folder / self.project.target).write_text(source)
            return await evaluate.execute(self.project, folder, CHECK)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", choices=["initial", "updated"])
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    if core.inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    path = FOLDER / f"transport-{args.revision}.json"
    path.with_suffix(".started").touch(exist_ok=False)
    with (
        TemporaryDirectory() as d,
        core.run_context.request_scope("diagnostic", "trial"),
    ):
        root = Path(d).resolve()
        (root / "public.py").write_text(CHECK)
        cfg = settings("solo", MODELS[1])
        cfg.update(max_cost_usd=0.004, max_turns=7)
        model = DiagnosticModel(cfg, asyncio.Semaphore(1))
        model.observed = []

        def factory(*args):
            ws = Check(*args)
            ws.project = SimpleNamespace(
                target="labels.py", domain="swe", case="labels"
            )
            return ws

        core.hitl.set_work_mode("auto")
        agent = core.CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=core.PROMPT,
        )
        result = await agent.run(TASK, reasoning="auto", session_id="diagnostic")
        row = {
            "sources": core.fingerprint(core.source_hashes()),
            "status": result["status"],
            "problems": model.problems,
            "tokens": model.usage()["tokens"],
            "cost": model.usage()["cost"],
            "steps": model.observed,
        }
        core.guard_text(json.dumps(row))
        core.freeze(path, row)
        print(row)


if __name__ == "__main__":
    asyncio.run(main())
