"""Exploratory only. Can the common runtime's additional local strategy solve the missed proof?"""

import asyncio

from src.harness.contracts import alternate_proof

from .run import ROOT, engine, read
from .transfer.projects import base, fixtures


async def main():
    task = read(ROOT / "transfer/manifest.json")["tasks"]["window"]
    body = alternate_proof(task["goal"], task["reference"])
    with fixtures():
        result = await base.grade("window", body, False)
    print(result["ok"], result["output"][-200:])
    engine.freeze(
        ROOT / "ablation.json",
        {
            "case": "window",
            "alternative": body,
            "ok": result["ok"],
            "axioms": result.get("axioms"),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
