"""Replay a known mutation and a known patch against the project's own tests.

This measures routing and live execution. It does not evaluate model ability.
"""

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.coding.workflows import automatic_swarm
from src.runtime import hitl

SOURCE = Path(__file__).resolve().parents[2] / "data/fieldtrial/src-toolz"
FILE = "toolz/itertoolz.py"
TEST = "toolz/tests/test_itertoolz.py"
OLD = "if k not in d:"
FAULT = "if k in d:"


class Actor:
    """Same workload for both arms. Request any observations the controller didn't obtain."""

    def __init__(self):
        self.calls = 0

    def usage(self):
        return {"calls": self.calls, "tokens": 0}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        self.calls += 1
        ctx = json.loads(messages[-1]["content"])
        if self.calls == 1:
            return schema.model_validate(
                {
                    "action": "plan",
                    "plan": ["Reproduce", "Read failure", "Repair", "Verify"],
                }
            )
        if self.calls == 2:
            args = {"path": FILE, "start": 613, "end": 630}
            tool = "read"
        elif self.calls == 3 or self.edited and not ctx["verified"]:
            args = {"name": "pytest"}
            tool = "check"
        elif self.edited:
            return schema.model_validate(
                {
                    "action": "finish",
                    "summary": "Patch verified by the registered suite.",
                }
            )
        elif not self.read_failure:
            tool = "read"
            args = {"path": TEST, "start": 267, "end": 284}
        else:
            tool = "edit"
            args = {"path": FILE, "old": FAULT, "new": OLD}
        return schema.model_validate({"action": "tool", "tool": tool, "args": args})

    @property
    def edited(self):
        return (self.root / FILE).read_text() == self.clean

    @property
    def read_failure(self):
        return any(
            row["turn"].get("tool") == "read" and row["turn"]["args"]["path"] == TEST
            for row in map(
                json.loads,
                next(self.root.glob(".sea/coding/*/decisions.jsonl"))
                .read_text()
                .splitlines(),
            )
        )


async def replay(enabled):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        shutil.copytree(
            SOURCE / "toolz",
            root / "toolz",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (root / "pytest.ini").write_text("[pytest]\naddopts = -p no:cacheprovider\n")
        actor = Actor()
        actor.root = root
        actor.clean = (root / FILE).read_text()
        start = actor.clean.index("def reduceby(")
        (root / FILE).write_text(
            actor.clean[:start] + actor.clean[start:].replace(OLD, FAULT, 1)
        )
        assert not actor.edited
        engine = CodingHarness(
            root,
            model=actor,
            config=automatic_swarm(
                {
                    "planning": "required",
                    "model": "offline-script",
                    "learn": False,
                    "max_turns": 10,
                    "max_delegates": 0,
                    "allow_web": False,
                    "orchestration": {
                        "enabled": True,
                        "local_slots": 1,
                        "allocation": {
                            "enabled": True,
                            "max_model_calls": 9,
                            "integration_calls": 4,
                        },
                    },
                    "swarm_obligation_control": enabled,
                    "required_checks": ["pytest"],
                    "checks": {
                        "pytest": [
                            "@sea-python",
                            "-m",
                            "pytest",
                            "-q",
                            "--tb=short",
                            TEST,
                        ]
                    },
                }
            ),
        )
        result = await engine.run("Repair reduceby in " + FILE, session_id="replay")
        directory = engine.workspace.directory
        events = (result["swarm_runtime"]["controller"] or {}).get("events", [])
        checks = []
        for path in sorted(directory.glob("[0-9]*.json")):
            row = json.loads(path.read_text())
            if row.get("check_workspace"):
                checks.append(
                    [
                        row["exit_code"],
                        row["output"].strip().splitlines()[-1].split(" in ")[0],
                    ]
                )
        assert (
            [x[0] for x in checks] == [1, 0]
            and actor.edited
            and result["status"] == "done"
        ), (checks, result["tools_used"])
        return {
            "enabled": enabled,
            "project": "toolz",
            "suite": TEST,
            "checks": checks,
            "script_turns": actor.calls,
            "tools": result["tools_used"],
            "automatic": [e["tool"] for e in events if e.get("automatic")],
            "transferable": result["completion"]["transferable"],
        }


async def main():
    with patch.object(hitl, "_work_mode", {"": "auto"}):
        return [await replay(a) for a in (False, True)]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
