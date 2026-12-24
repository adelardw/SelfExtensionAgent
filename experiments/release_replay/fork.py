"""Reconstruct prior waves without charging new calls. Only changed branches run."""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx

from . import adaptive, checks, run, score

ROOT = Path("data/release_replay")
OUT = ROOT / "fork"


async def replay(client, root, record, live):
    c = run.CASES[record["task"]]
    model = record["model"]
    original = record["calls"]
    meter = run.cloud.Meter(client, model)
    meter.calls.append(original[0])
    events = []
    changed = []

    async def generate(meter, root, c, mode, packet, actor, parent=None, role=None):
        i = len(meter.calls)
        prev = original[i]
        if parent == prev["parent"] and role == prev["role"]:
            meter.calls.append(prev)
            return prev
        assert i == 3 and prev["parent"] == "main" and parent != "main"
        changed.append(parent)
        if not live:
            meter.calls.append(prev)
            return prev
        draft = packet["draft"]
        donor = next(x for x in meter.calls if x["actor"] == parent)
        assert draft == donor["body"]
        status = donor["bad"]
        instruction = (
            packet["instruction"]
            + " Retain the partial implementation. Correct it in place using line edits."
        )

        def follow(case, calls, context, worker):
            return "edit", draft, instruction, status

        with patch.object(adaptive, "route", follow):
            return await adaptive.propose(
                meter, root, c, mode, packet, actor, parent, role
            )

    with (
        patch.object(run, "generate", generate),
        patch.dict(run.cloud.LIMITS, run.LIMITS),
    ):
        winner = await run.solve(meter, root, c, "body", "swarm", events)
    if not changed:
        assert (
            len(meter.calls) == len(original)
            and (winner.source if winner else None) == record["answer"]
        )
        return None
    return {
        "parent": changed[0],
        "last": meter.calls[-1],
        "answer": winner.source if winner else None,
        "events": events,
    }


async def main(live):
    from src.llm.llm import api_key

    headers = {"Authorization": "Bearer " + api_key()} if live else {}
    OUT.mkdir(exist_ok=True)
    async with httpx.AsyncClient(
        headers=headers, trust_env=False, timeout=42
    ) as client:
        with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
            for path in sorted((ROOT / "c").glob("*swarm.json")):
                record = score.read(path)
                output = OUT / path.name
                if live and output.exists():
                    continue
                t = time.monotonic()
                async with asyncio.timeout(run.LIMITS["seconds"] - record["elapsed"]):
                    result = await replay(client, root, record, live)
                if result:
                    print(
                        path.name,
                        result["parent"],
                        result["last"]["bad"] if live else "planned",
                        flush=True,
                    )
                    if live:
                        run.save(
                            output,
                            {
                                **result,
                                "source": run.sha(path.read_bytes()),
                                "elapsed": time.monotonic() - t,
                            },
                        )
            if live:
                for path in sorted(OUT.glob("*swarm.json")):
                    r = score.read(path)
                    k = path.name.split("-")[1]
                    if r["answer"]:
                        print(
                            path.name,
                            await checks.grade(
                                root, run.CASES[k], r["answer"], hidden=True
                            ),
                        )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] == ["--live"]))
