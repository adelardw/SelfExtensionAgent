"""Exercise real scheduler nodes with synthetic jobs and a single generation slot.
No network, inference, saved sessions or speculative copies of a repository.
"""

import asyncio
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.minds import MindScheduler
from src.coding.supervisor import Supervisor
from src.coding.swarm_feedback import Offer, choose


async def run(groups=100, children=99):
    started = time.monotonic()
    count = groups * (1 + children)
    control = SessionControl()
    peak = active = jobs = 0
    received = set()
    with TemporaryDirectory() as tmp:
        supervisor = Supervisor(Path(tmp), control, SimpleNamespace(), False)
        scheduler = MindScheduler(
            control,
            supervisor,
            {
                "max_nodes": count + 1,
                "max_depth": 2,
                "local_slots": 1,
                "max_branches": max(groups, children),
            },
        )
        scheduler.nodes["main"].memory.reads["private"] = "private"

        async def wave(parent, n):
            actions = (
                Offer(
                    "implement",
                    5,
                    {"target_function": f"{parent}-{i}"},
                    "inspect interface",
                )
                for i in range(n)
            )
            selected = choose(actions, min(n, scheduler.remaining), 9000 * count)
            branches = [
                Branch(mode=a.role, task=a.instruction, context="isolated", tools=[])
                for a, _ in selected
            ]
            rows = await scheduler.group(
                parent, branches, worker, packets=[a.context for a, _ in selected]
            )
            if len(rows) != n or any(r["status"] != "done" for r in rows):
                raise ValueError("Missing or interrupted worker")

        async def worker(node, packet):
            if node.memory.reads or not packet["target_function"].startswith(
                node.parent + "-"
            ):
                raise ValueError("Incorrect inheritance")

            async def simulated():
                nonlocal active, peak, jobs
                active += 1
                peak = max(active, peak)
                await asyncio.sleep(0)
                received.add(packet["target_function"])
                active -= 1
                jobs += 1

            await scheduler.call(node, simulated)
            if node.depth == 1:
                await wave(node.id, children)

        await wave("main", groups)
        if not (
            scheduler.created == jobs == len(received) == count
            and peak == 1
            and not scheduler.remaining
        ):
            raise ValueError("Scheduler accounting failed")
        return {
            "synthetic": True,
            "model_calls": 0,
            "parents": groups,
            "children_per_parent": children,
            "nodes_excluding_root": scheduler.created,
            "packets": len(received),
            "peak_slot_use": peak,
            "checkpoint": False,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
