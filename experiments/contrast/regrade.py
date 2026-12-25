"""Optional macOS/Linux audit for executable extensions. Offline check never runs sources."""

import asyncio
import json
import sys
from pathlib import Path

from experiments.contrast_line.design import dump, sha

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ("feedback", "return", "contract")


def study(name):
    return ROOT / "experiments" / ("contrast_" + name)


def read(name, file):
    return json.loads((study(name) / (file + ".json")).read_bytes())


def proposals(name, entry):
    if name == "feedback":
        return [
            entry["seed"],
            *(item for group in entry["arms"].values() for item in group),
        ]
    return [entry]


def source_map():
    for name in STUDIES:
        store = ROOT / "data/eval" / ("contrast-" + name)
        sources = {}
        records = read(name, "receipts")
        for j, entry in enumerate(records):
            raw = json.loads((store / f"{j}.json").read_bytes())
            for x in proposals(name, raw):
                text = x.pop("source")
                if sha(text.encode()) != x["digest"]:
                    raise ValueError("unbound source")
                sources[x["digest"]] = text
            if raw != entry:
                raise ValueError("different collection")
        with (study(name) / "sources.json").open("x") as f:
            f.write(dump(sources))


def verify():
    hashes = {}
    for name in STUDIES:
        path = study(name) / "sources.json"
        table = read(name, "sources")
        if any(sha(text.encode()) != h for h, text in table.items()):
            raise ValueError("changed code")
        records = read(name, "receipts")
        if set(table) != {
            x["digest"] for entry in records for x in proposals(name, entry)
        }:
            raise ValueError("source coverage")
        if not all(d in table for g in read(name, "grades").values() for d in g):
            raise ValueError("grade source")
        hashes[name] = sha(path.read_bytes())
    return hashes


async def regrade():
    from experiments.contrast_repair.dataset import check, decode
    from src.security.integrity import require_integrity

    require_integrity()
    verify()
    limit = asyncio.Semaphore(3)
    for name in STUDIES:
        panel = "fork" if name == "contract" else "feedback"
        public = read(panel, "public")
        audit = read(panel, "audit")
        sources = read(name, "sources")
        jobs = []

        async def one(
            k, h, expected, public=public, audit=audit, sources=sources, name=name
        ):
            async with limit:
                pairs = []
                for tests in [public[k]["tests"], audit[k]]:
                    status, values = await check(k, "solve", sources[h], decode(tests))
                    pairs.append((status, values))
                got = {
                    "public": pairs[0][1],
                    "held": pairs[1][1],
                    "status": [s for s, _ in pairs],
                }
                if got != expected:
                    raise ValueError((name, k, h, "different grade"))

        for k, grades in read(name, "grades").items():
            jobs.extend(one(k, h, v) for h, v in grades.items())
        await asyncio.gather(*jobs)
        print(name, len(jobs), "rechecked")


if __name__ == "__main__":
    if sys.argv[1:] == ["--export"]:
        source_map()
    elif sys.argv[1:] == ["--sandbox"]:
        asyncio.run(regrade())
    else:
        print(dump(verify()), end="")
