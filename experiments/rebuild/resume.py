"""Run archive diagnostic from the project with a single frozen prefix."""

import asyncio
from unittest.mock import patch

from . import archive
from . import run as paired

save = archive.run.save
run = archive.CodingHarness.run
state = {}


async def inspect(self, *args, **kwargs):
    result = await run(self, *args, **kwargs)
    state["completion"] = result["completion"]["state"]
    return result


def logged(path, row):
    row.update(state)
    print(row["status"], row["completion"], row["registered"], row["usage"]["calls"])
    save(paired.ROOT / "local" / "workspace.json", row)


if __name__ == "__main__":
    with (
        patch.object(archive.CodingHarness, "run", inspect),
        patch.object(archive.run, "save", logged),
    ):
        asyncio.run(archive.main())
