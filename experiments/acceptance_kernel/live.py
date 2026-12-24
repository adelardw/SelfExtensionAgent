"""One real host contract, separate from the public and post-run checks."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from experiments.seven.limits import TOOLS, allowed
from experiments.seven.projects import MODELS, PROJECTS, grade, install, settings, tree
from experiments.seven.transfer import CASES
from src.coding.harness import CodingHarness, Workspace
from src.coding.model import OpenRouterModel
from src.coding.orchestration import Orchestrator
from src.harness.verification import Reference
from src.runtime import hitl


async def run():
    from src.llm.llm import api_key, openrouter_base_url

    if openrouter_base_url() != "https://openrouter.ai/api/v1" or not (
        api_key() or ""
    ).startswith("sk-or-"):
        raise ValueError("OpenRouter credentials required")
    _, entry, goal, _, hidden = CASES["idna"]
    with patch.dict(PROJECTS, CASES):
        files = tree("idna")
    # Three hand-computed examples. The larger randomized grader stays sealed.
    refs = {
        entry: Reference(
            "intranges_from_list",
            (
                ([[]], []),
                ([[0, 0]], [1]),
                ([[2, 1, 1, 0]], [3]),
                ([[0, 2, 2]], [1, (2 << 32) + 3]),
            ),
        )
    }
    opts = settings(MODELS[0], "D")
    opts.update(
        check_receipt=True, swarm_auto_check=True, max_delegates=0, reproduce_first=True
    )
    opts["orchestration"]["max_nodes"] = 1

    class Scoped(Orchestrator):
        async def prepare(self, task):
            await super().prepare(task)
            self.scheduler.nodes["main"].ceiling &= TOOLS

    class Limited(Workspace):
        async def execute(self, name, args, readonly=False):
            if name not in TOOLS or not allowed(name, args, entry):
                return {
                    "ok": False,
                    "denied": True,
                    "output": "Outside the experiment scope",
                }
            return await super().execute(name, args, readonly)

        async def preview_candidate(self, name, path, source, *, expected=None):
            if name != "pytest" or path != entry:
                return None
            return await self.snapshot_check(name, candidate=(path, source, expected))

    with (
        patch("src.coding.orchestration.Orchestrator", Scoped),
        tempfile.TemporaryDirectory() as work,
        patch.object(hitl, "_work_mode", {"": "auto"}),
    ):
        root = Path(work).resolve()
        install(root, files)
        engine = CodingHarness(
            root,
            model=OpenRouterModel(opts),
            config=opts,
            workspace_factory=Limited,
            acceptance_references=refs,
        )
        result = await engine.run(
            goal
            + " Only edit "
            + entry
            + ". Reproduce with pytest first. Verify after editing."
        )
        files[entry] = engine.workspace.path(entry).read_bytes()
        return {
            "case": "idna",
            "model": MODELS[0],
            "checks": result["checks_passed"],
            "status": result["status"],
            "grades": await grade(files, hidden),
            "calls": result["calls"],
            "tokens": result["tokens"],
            "cost": result["cost"],
            "failed_requests": result["failed_requests"],
            "reference_events": [
                e["reason"]
                for e in result["swarm_runtime"]["events"]
                if e["action"] == "reference"
            ],
            **{
                k: result["completion"][k]
                for k in ("acceptance", "verification_scope", "transferable", "state")
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(asyncio.run(run()), indent=2))
