"""Run one tiny host-controlled fixture through the real check runner.

No network or LLM. Run with python -m experiments.architecture_review.acceptance.
"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.coding.context import ExperienceStore
from src.coding.harness import CodingHarness
from src.harness.verification import Reference
from src.runtime import hitl

from .audit import Planner


class Edit(Planner):
    def __init__(self, correct):
        self.content = (
            "def inc(x): return x + 1\n" if correct else "def inc(x): return 1\n"
        )

    async def __call__(self, messages, schema, effort):
        if not self.calls:
            return await super().__call__(messages, schema, effort)
        self.account()
        if self.calls == 2:
            return schema.model_validate(
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": "a.py", "content": self.content},
                }
            )
        if self.calls == 3:
            return schema.model_validate(
                {"action": "tool", "tool": "check", "args": {"name": "unit"}}
            )
        return schema.model_validate({"action": "finish", "summary": "Checked inc."})


async def trial(correct, host):
    with TemporaryDirectory() as tmp, patch.object(hitl, "_work_mode", {"": "auto"}):
        root = Path(tmp).resolve()
        (root / "unit.py").write_text("from a import inc\nassert inc(0) == 1\n")
        refs = (
            {"a.py": Reference("inc", (([0], 1), ([1], 2), ([-1], 0)))}
            if host
            else None
        )
        engine = CodingHarness(root, model=Edit(correct), acceptance_references=refs)
        engine.base_config.update(
            checks={"unit": ["python3", "unit.py"]},
            required_checks=["unit"],
            planning="required",
            max_turns=5,
            max_failed_checks=1,
            max_delegates=0,
        )
        result = await engine.run(
            "Create a.py with inc(x) returning x plus one", session_id="audit"
        )
        report = result["swarm_runtime"]
        return {
            "implementation": "increment" if correct else "constant",
            "host_reference": host,
            "status": result["status"],
            "checks_passed": result["checks_passed"],
            "reference_events": [
                e["reason"] for e in report["events"] if e["action"] == "reference"
            ],
            "scope": result["completion"]["verification_scope"],
            "transferable": result["completion"]["transferable"],
            "stored_episodes": len(ExperienceStore(root).items),
        }


async def audit():
    return [
        await trial(correct, host)
        for correct in (False, True)
        for host in (False, True)
    ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(audit()), indent=2))
