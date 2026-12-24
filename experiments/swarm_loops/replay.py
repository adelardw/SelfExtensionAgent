"""Fixed-pool replay of both observers. No provider, hidden verdicts after selection only."""

import asyncio
import json

from src.harness.loops import LoopSwarm, extract
from src.harness.pruned import PrunedSwarm
from src.security.integrity import inspect, source_hashes

from .analyze import ROOT, read, summary
from .run import SUITE, check, digest, freeze


async def replay(case, arm, controller):
    row = read(ROOT / "selection" / f"{case}-{arm}.json")
    task = SUITE[case]

    async def verify(label, source):
        return await check(task, label, source)

    engine = controller(task.tests, verify, None)
    for name, e in zip(
        row["used"], [e for e in row["events"] if e["kind"] == "ask"], strict=True
    ):
        text = read(ROOT / "calls" / (name + ".json"))["source"]
        engine.add(extract(text, e["actor"], e["targets"], task.tests))
    winner = None
    for original in engine.originals:
        if await engine.check(None, original):
            winner = engine.winner(original)
            break
    if not winner:
        winner, _ = await engine.observe(engine.candidates())
    if engine.invalid:
        raise ValueError("Invalid check")
    return {
        "selected": digest(winner.encode()) if winner else None,
        "checks": engine.spent,
        "events": engine.events,
    }


def confirm():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity")
    # Only the new alternative observer may have been added to the study snapshot.
    tree = source_hashes()
    tree.pop("src/harness/pruned.py", None)
    if (
        digest(json.dumps(tree, sort_keys=True).encode())
        != read(ROOT / "manifest.json")["core"]
    ):
        raise ValueError("Implementation changed")
    summary()


async def main():
    confirm()
    out = {}
    for case in SUITE:
        for arm in ("pool", "selective", "broadcast"):
            out[f"{case}-{arm}"] = {
                name: await replay(case, arm, c)
                for name, c in (("original", LoopSwarm), ("pruned", PrunedSwarm))
            }
    freeze(ROOT / "replay.json", out)
    for key, pair in out.items():
        scores = read(ROOT / "census" / (key.split("-")[0] + ".json"))["grades"]
        print(
            key,
            [
                (r["checks"], scores[r["selected"]][1] if r["selected"] else 0)
                for r in pair.values()
            ],
        )


if __name__ == "__main__":
    asyncio.run(main())
