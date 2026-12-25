"""Measure the follow-up only, after matching initial inspections. No provider."""

import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import CodingHarness, Workspace
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import Supervisor


class Reader:
    """One deterministic policy in both arms. Read a file only on a cache miss."""

    def __init__(self):
        self.calls = self.reads = self.input_bytes = 0

    async def __call__(self, messages, schema, effort):
        self.calls += 1
        self.input_bytes += len(
            json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
        )
        packet = json.loads(messages[-1]["content"])
        name, field = packet["task"].split()
        text = packet["working_memory"]["inspected_content"].get(name, "")
        value = re.search(rf"{field}=(\d+)", text)
        if value:
            return schema.model_validate({"action": "finish", "summary": value[1]})
        self.reads += 1
        return schema.model_validate(
            {"action": "tool", "tool": "read", "args": {"path": name}}
        )


async def trial(same_source, strategy, padding=0):
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        directory = root / ".sea" / "coding" / "replay"
        directory.mkdir(parents=True)
        (root / "one.txt").write_text("start=12\nend=39\n" + "x" * padding)
        (root / "two.txt").write_text("start=17\nend=42\n")
        model, control = Reader(), SessionControl()
        control.execution = "auto"
        control.supervisor = Supervisor(directory, control, model, False)
        harness = CodingHarness(
            root, model=model, config={"navigation": {"backend": "lexical"}}
        )
        harness.control = control
        owner = Orchestrator(
            harness,
            Workspace(root, directory, {}),
            control.supervisor,
            {
                "critic": {"enabled": False},
                "decision": {"max_calls": 0},
                "local_slots": 1,
                "cloud_slots": 1,
                "max_nodes": 3,
                "worker_source_bytes": 0,
            },
        )

        async def inspect(task):
            job = Branch(mode="inspect", task=task, tools=["read"])
            (out,) = await owner.scheduler.group("main", [job], owner.run_mind)
            if out["status"] != "done":
                raise RuntimeError(out)
            return owner.scheduler.nodes[out["id"]]

        try:
            first = await inspect("one.txt start")
            if first.memory.summary != "12":
                raise RuntimeError("Bad initial inspection")
            model.calls = model.reads = model.input_bytes = 0
            task = "one.txt end" if same_source else "two.txt end"
            if strategy != "fresh":
                result = await owner.ws.execute(
                    "resume_agent",
                    {"id": first.id, "instructions": task, "memory": strategy},
                )
                if not result["ok"]:
                    raise RuntimeError(result)
                node = first
            else:
                node = await inspect(task)
            if node.memory.summary != ("39" if same_source else "42"):
                raise RuntimeError("Wrong result")
            return {
                "calls": model.calls,
                "reads": model.reads,
                "input_bytes": model.input_bytes,
            }
        finally:
            await owner.close()


async def main():
    for padding in (0, 1200):
        for same in (True, False):
            arms = {
                name: await trial(same, name, padding)
                for name in ("fresh", "keep", "summary", "auto")
            }
            print(json.dumps({"padding": padding, "same_source": same, **arms}))


if __name__ == "__main__":
    asyncio.run(main())
