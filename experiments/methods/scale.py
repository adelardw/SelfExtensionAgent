"""Real scheduler and on-disk recovery, synthetic workers with no inference."""

import asyncio
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.harness import Workspace
from src.coding.minds import MindScheduler
from src.coding.supervisor import Supervisor
from src.security.integrity import inspect, source_hashes

from .field import core


async def run(count=10000, slots=8):
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    cfg = {
        "max_nodes": count + 1,
        "max_branches": count,
        "local_slots": slots,
        "node_harnesses": {
            "thin": {"tools": ["read"], "context": "isolated"},
            "summary": {"tools": ["math"]},
        },
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d).resolve()
        folder = path / ".sea" / "scale"
        folder.mkdir(parents=True)
        ws = Workspace(path, folder, {})

        def build(resume):
            control = SessionControl()
            log = Supervisor(folder, control, SimpleNamespace(), False)
            return MindScheduler(control, log, dict(cfg, resume=resume), ws)

        scheduler = build(False)
        running = peak = 0

        async def worker(node):
            async def delay():
                nonlocal running, peak
                running += 1
                peak = max(running, peak)
                await asyncio.sleep(0)
                running -= 1
                return node.task

            return await scheduler.call(node, delay)

        wave = [
            Branch(
                mode="review",
                tools=[],
                task=str(i),
                harness="thin" if i % 2 else "summary",
            )
            for i in range(count)
        ]
        start = time.monotonic()
        results = await scheduler.group("main", wave, worker)
        sent = time.monotonic()
        restored = build(True)
        done = time.monotonic()
        assert len(results) == count and all(
            x["status"] == "done" and x["result"] == str(i)
            for i, x in enumerate(results)
        )
        assert (
            len(restored.nodes) == count + 1
            and not restored.remaining
            and 0 < peak <= slots
        )
        for key, node in restored.nodes.items():
            assert (
                node.binding == scheduler.nodes[key].binding
                and node.status == scheduler.nodes[key].status
            )
        ws._scratch.cleanup()
        return {
            "sources": core.fingerprint(source_hashes()),
            "logical_workers": count,
            "slots": slots,
            "peak": peak,
            "model_calls": 0,
            "seconds": round(sent - start, 3),
            "restore_seconds": round(done - sent, 3),
            "checkpoint_bytes": (folder / "minds.json").stat().st_size,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
