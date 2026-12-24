"""Offline-only checks of v1 and v2 inventories. No model or live mode."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from src.harness.continual import Profile
from src.security.integrity import source_hashes

from . import code_transfer, holdout, integration, stream


async def guard():
    """Post-hoc sensitivity using only actions that were actually recorded."""
    seq = stream.tasks()
    result = {}
    for i, model in enumerate(stream.MODELS):
        pairs = await stream.run_lane(stream.Lane(i, None), seq, False)
        scores = await stream.evaluate(seq, [pairs], False)
        p = Profile(model, "stream", conservative=True)
        chosen = []
        for start in range(0, len(pairs), stream.BLOCK):
            form = p.choose("py", allowed=stream.FORMS)
            block = pairs[start : start + stream.BLOCK]
            if any(form not in (a["form"], b["form"]) for a, b in block):
                break
            for a, b in block:
                row = a if a["form"] == form else b
                if row["status"] != "unavailable":
                    p.observe("py", form, row["status"])
                chosen.append((a, row))
        result[model] = {
            "supported_prefix": len(chosen),
            "summary": stream.summary(chosen, scores),
        }
    print(json.dumps(result, indent=2))


async def main():
    before = undo(source_hashes(), "continual/wire")
    with patch.object(stream, "source_hashes", return_value=before):
        await stream.execute(SimpleNamespace(action="report", n=1000))
    now = undo(source_hashes(), "continual/guard")
    with patch.multiple(
        stream,
        ROOT=holdout.ROOT,
        CFG=dict(stream.CFG, structured_output="auto"),
        source_hashes=lambda: now,
    ):
        await holdout.run("report")
    with patch.object(integration.v1.core, "source_hashes", return_value=now):
        await integration.execute(["report"])


if __name__ == "__main__":
    asyncio.run(main())
    active = undo(source_hashes(), "collective_policy")
    with patch.object(stream, "source_hashes", return_value=active):
        code_transfer.run(["report"])
