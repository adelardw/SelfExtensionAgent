"""Resume the frozen generation queue after a rate limit. Do not retry missing cells."""

import asyncio
import json
from types import SimpleNamespace

from . import generate


async def paced(*jobs):
    for i, job in enumerate(jobs):
        try:
            await job
        except RuntimeError as err:
            if str(err) != "Provider not available":
                raise
            errors = [
                json.loads(p.read_bytes())["problems"]
                for p in (generate.ROOT / "pool").glob("*-?.json")
            ]
            statuses = [s for items in errors for _, _, s in items if s]
            if any(s != 429 for s in statuses) or statuses.count(429) > 4:
                for pending in jobs[i + 1 :]:
                    pending.close()
                raise
            await asyncio.sleep(45)
        await asyncio.sleep(4)


async def resume():
    generate.asyncio = SimpleNamespace(gather=paced, Semaphore=asyncio.Semaphore)
    await generate.main(generate.ROOT / "pool", True)


if __name__ == "__main__":
    asyncio.run(resume())
