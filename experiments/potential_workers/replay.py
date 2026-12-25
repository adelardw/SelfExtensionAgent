"""One generation slot, fixed parent, same four possible file inspections."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.control import SessionControl
from src.coding.harness import CodingHarness, Turn, Workspace
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor

QUESTIONS = [
    "Cache eviction a.txt",
    "Stream buffer b.txt",
    "Database records c.txt",
    "Parser crash d.txt",
]


class Reader:
    def __init__(self):
        self.calls = 0

    async def __call__(self, messages, schema, effort):
        self.calls += 1
        packet = json.loads(messages[-1]["content"])
        name = packet["task"].split()[-1]
        text = packet["working_memory"]["inspected_content"].get(name, "")
        if not text:
            return schema.model_validate(
                {"action": "tool", "tool": "read", "args": {"path": name}}
            )
        return schema.model_validate(
            {"action": "finish", "summary": "found" if "marker" in text else "miss"}
        )


async def trial(marker, policy):
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        directory = root / ".sea" / "coding" / "replay"
        directory.mkdir(parents=True)
        for question in QUESTIONS:
            filename = question.split()[-1]
            (root / filename).write_text("marker" if marker == filename else "absent")
        model, control = Reader(), SessionControl()
        control.execution = "auto"
        control.supervisor = Supervisor(directory, control, model, False)
        harness = CodingHarness(
            root, model=model, config={"navigation": {"backend": "lexical"}}
        )
        harness.control = control
        o = Orchestrator(
            harness,
            Workspace(root, directory, {}),
            control.supervisor,
            {
                "critic": {"enabled": False},
                "decision": {"max_calls": 0},
                "local_slots": 1,
                "cloud_slots": 1,
                "max_nodes": 5,
                "max_branches": 4,
                "root_delegation_min_observations": 0,
                "worker_source_bytes": 0,
                "potential_workers": True,
            },
        )
        o.scheduler.nodes["main"].task = "Investigate parser crash"
        seen = []
        found = None
        try:
            for step in range(len(QUESTIONS)):
                batch = QUESTIONS if step == 0 else []
                if policy == "fifo":
                    batch = QUESTIONS[step : step + 1]
                turn = Turn(
                    action="delegate",
                    task="Locate evidence",
                    role="inspect",
                    schedule="select" if policy == "ranked" else "now",
                    branches=[{"mode": "inspect", "task": q} for q in batch],
                )
                results = await o.dispatch(turn)
                for result in results:
                    if result["status"] != "done":
                        raise RuntimeError(result)
                    node = o.scheduler.nodes[result["id"]]
                    name = node.task.split()[-1]
                    if name in seen or name not in node.memory.files:
                        raise RuntimeError("Missing or repeated source inspection")
                    seen.append(name)
                    if node.memory.summary == "found":
                        found = name
                if found or policy == "eager":
                    break
            if (
                found != marker
                or model.calls != 2 * len(seen)
                or (
                    (policy == "eager" or marker is None)
                    and len(seen) != len(QUESTIONS)
                )
            ):
                raise RuntimeError((marker, policy, seen, found, model.calls))
            return {
                "inspected": seen,
                "worker_calls": model.calls,
                "parent_dispatches": step + 1,
            }
        finally:
            await o.close()


async def run():
    return {
        marker or "absent": {
            p: await trial(marker, p) for p in ("eager", "fifo", "ranked")
        }
        for marker in [q.split()[-1] for q in QUESTIONS] + [None]
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
