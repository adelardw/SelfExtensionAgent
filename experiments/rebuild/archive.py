"""Diagnostic only. Replay an archived first draft and check, then hand off to the real model."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.chain.final import CASES, base
from experiments.discovery import run
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.harness.discovery import threshold
from src.harness.recovery import fingerprint
from src.runtime import hitl, run_context
from src.security.integrity import require_integrity, source_hashes

ROOT = Path(__file__).parent
CASE = CASES["filters"]
FILES = json.loads((ROOT.parent / "chain/repeat/filters-0-chain.json").read_text())[
    "answer"
]


class Lab(Workspace):
    async def overview(self):
        return {"paths": ["public.py"], "writable": ["glue.py"]}

    async def execute(self, name, args, readonly=False):
        from experiments.project_compare.run import clean

        if name in {"write", "edit"} and (
            args.get("path") != "glue.py" or "changes" in args
        ):
            return {"ok": False, "output": "Only glue.py can change."}
        if name not in {"write", "edit", "check", "read", "tree", "grep", "think"}:
            return {"ok": False, "output": "Unavailable"}
        result = await super().execute(name, args, readonly)
        if isinstance(result.get("output"), str):
            result["output"] = clean(result["output"])
        return result

    async def snapshot_check(self, name, network=False):
        assert name == "public" and not network
        return await base.grade(
            CASE, {"glue": self.path("glue.py").read_text()}, "glue"
        )


class Resume(run.TrialModel):
    prefix = 0

    async def __call__(self, messages, schema, effort):
        if self.prefix < 2:
            assert _active.get() == "main"
            tool, args = [
                ("write", {"path": "glue.py", "content": FILES["glue"]}),
                ("check", {"name": "public"}),
            ][self.prefix]
            self.prefix += 1
            return schema.model_validate({"action": "tool", "tool": tool, "args": args})
        return await super().__call__(messages, schema, effort)


async def main():
    require_integrity()
    cfg = run.config(run.MODELS[0], "search")
    cfg.update(swarm_rebuild=True, max_turns=9)
    rows = base.config(CASE, "unused", "chain")["public_case_examples"]["glue"]
    d = threshold("glue.py", CASE["task"], list(rows.values()))
    assert (
        d
        and (await base.grade(CASE, FILES, "glue"))["ok"]
        and not (await base.grade(CASE, FILES))["ok"]
    )
    Lab.experiment_domains = {"public": d}
    with TemporaryDirectory() as td, run_context.request_scope("archived", "trial"):
        root = Path(td).resolve()
        (root / "public.py").write_text("\n".join(rows.values()))
        hitl.set_work_mode("auto")
        model = Resume(cfg, asyncio.Semaphore(1))
        engine = CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=Lab,
            system_prompt=run.CONTRACT,
        )
        result = await engine.run(
            "Only implement glue.py. Other modules are out of scope. "
            + CASE["task"]
            + " Run check public after edits.",
            reasoning="low",
            session_id="archive",
        )
        new = (root / "glue.py").read_text()
        files = {**FILES, "glue": new}
        out = {
            "status": result["status"],
            "runtime": fingerprint(source_hashes()),
            "script": fingerprint(Path(__file__).read_text()),
            "model": cfg["model"],
            "registered": "public" in engine.workspace.passed,
            "before": fingerprint(FILES),
            "after": fingerprint(files),
            "replacement": new,
            "usage": model.usage(),
            "public": (await base.grade(CASE, files, "glue"))["ok"],
            "held_out": (await base.grade(CASE, files))["ok"],
            "events": [
                e
                for e in result["swarm_search"]
                if e["kind"].startswith(("experiment-", "rebuild-"))
            ],
        }
        print(out["status"], out["public"], out["held_out"], out["events"])
        run.save(ROOT / "archive.json", out)


if __name__ == "__main__":
    asyncio.run(main())
