"""Conservatively debit failed or interrupted transport. Never resample a started slot."""

import argparse
import asyncio
import json

from .. import run


async def resume(model, live):
    raw = run.engine.request
    gate = asyncio.Semaphore(1)

    async def charged(messages, effort, key, live):
        async with gate:
            stem = run.ROOT / model / key
            file = stem.with_suffix(".json")
            if stem.with_suffix(".started").exists() and not file.exists():
                raise RuntimeError(
                    "unresolved reservation; reconcile before continuing"
                )
            try:
                row = await raw(messages, effort, key, live)
            except RuntimeError:
                if not file.exists():
                    raise
                row = json.loads(file.read_text())
                if not any(p[2] == 429 for p in row["problems"]):
                    raise
                await asyncio.sleep(10)
            usage = row["usage"]
            if (
                usage["calls"] == 0
                and usage["failed_requests"] == 1
                and not row["source"]
                and any(p[2] == 429 for p in row["problems"])
            ):
                # Logical admission only. Preserve the provider receipt verbatim.
                return {**row, "usage": {**usage, "calls": 1}}
            return row

    run.engine.request = charged
    try:
        await run.main(model, live)
    finally:
        run.engine.request = raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=run.MODELS)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    asyncio.run(resume(args.model, args.live))
