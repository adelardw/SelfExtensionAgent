"""Full preview replication. The first experiment only executed registered checks."""

import asyncio
import sys
from unittest.mock import patch

from . import run as pilot


class Lab(pilot.Lab):
    async def preview_candidate(self, name, path, source, *, expected=None):
        if not expected and self.path(path).exists():
            raise ValueError("Existing path requires an edit")
        return await self.snapshot_check(name, candidate=(path, source, expected))


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["project_information/full.py"] = pilot.core.fingerprint(
        (pilot.BASE / "full.py").read_text()
    )
    frozen["preview"] = (
        "Explicit offline preview of all modules, same cases, caps and stopping rules. Do not pool with the final-check-only run."
    )
    return frozen


ROOT = pilot.BASE / "full_runs"
SHARDS = 6


async def main():
    args = sys.argv[1:]
    with patch.object(pilot, "ROOT", ROOT), patch.object(pilot, "Lab", Lab):
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            pilot.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").exists():
            raise ValueError("prepare first")
        pilot.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await pilot.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("explicit --live required")
        if args[0] == "live":

            async def shard(i):
                p = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.project_information.full",
                    str(i),
                    "--live",
                )
                return await p.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(SHARDS)):
            for job in list(pilot.jobs())[int(args[0]) :: SHARDS]:
                await pilot.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
