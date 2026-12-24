"""Execute archived submissions in the same clean room. Never call a model."""

import asyncio
import json

from . import run as r


async def main():
    records, jobs = r.design()
    scores = json.loads((r.DATA / "scores.json").read_text())
    checked = full = 0
    for k, i, _ in jobs:
        name = f"{k}-{i}"
        raw = json.loads((r.DATA / f"{name}.json").read_text())
        score = scores[name]
        if r.digest(raw) != score["hash"]:
            raise ValueError(name)
        for z in raw["seeds"] + list(raw["options"].values()):
            source = z["source"]
            bad = await r.tasks.grade(records[k], source) if source else None
            if bad != z["failed"]:
                raise ValueError((name, "public", z["input"]))
            checked += bool(source)
            if bad == []:
                ok = await r.tasks.grade(records[k], source, True) == []
                if score[z["input"]] is not ok:
                    raise ValueError((name, "supplementary", z["input"]))
                full += 1
    print(f"Matched {checked} public submissions and {full} supplementary results")


if __name__ == "__main__":
    asyncio.run(main())
