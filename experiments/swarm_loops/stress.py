"""Post hoc sensitivity of the four cache successes to initial state size."""

import asyncio

from .analyze import ROOT, read
from .census import enumerate_rows
from .private import EXTRA
from .replay import confirm
from .run import SUITE, check, freeze

PROBE = """assert touch(('a','b'),'a',1) == (('a',), True)
assert touch(('a','b'),'c',1) == (('c',), False)"""


async def main():
    confirm()
    task = SUITE["cache"]
    data = read(ROOT / "census" / "cache.json")
    rows, _ = enumerate_rows("cache", task)
    results = {}
    for h in data["pools"]["pool"]:
        if data["grades"][h][1]:
            result = await check(task, None, rows[h], EXTRA["cache"] + "\n" + PROBE)
            if type(result) is not bool:
                raise RuntimeError("Unknown verdict")
            results[h] = result
    freeze(ROOT / "stress.json", results)
    print("Survived", sum(results.values()), "of", len(results))


if __name__ == "__main__":
    asyncio.run(main())
