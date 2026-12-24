"""Replay the frozen assemblies on the independent discrete oracle."""

import asyncio
import json

from .chain import digest
from .chain_stress import probe
from .recompose import ROOT, SERIES, chain


async def replay():
    report = json.loads((ROOT / "recomposed.json").read_text())
    metrics = {}
    for arm in chain.ARMS:
        sources = report["arms"][arm]["sources"]
        prefix = []
        scores = []
        for i, name in enumerate(sources):
            if name not in {f"{run}/{arm}-{i}.json" for run in SERIES}:
                raise ValueError("Unexpected archive entry")
            row = json.loads((ROOT / name).read_text())
            if digest(row["source"].encode()) != row["hash"]:
                raise ValueError("Source changed")
            prefix.append(row["source"])
            scores.append(await probe(i, prefix))
        metrics[arm] = scores
    print(metrics)
    if metrics != json.loads((ROOT / "recomposed_stress.json").read_text()):
        raise ValueError("Oracle replay mismatch")


if __name__ == "__main__":
    asyncio.run(replay())
