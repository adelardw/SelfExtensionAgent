"""Second independent panel. Only cases, output folder and checked source version change."""

import asyncio
import sys
from unittest.mock import patch
from . import run, controls, fresh_controls, fresh_tasks

ROOT = run.BASE / "fresh"
original = run.manifest


def manifest():
    data = original()
    for path in ["fresh.py", "fresh_tasks.py", "fresh_controls.py"]:
        data["files"]["collective_runtime/" + path] = run.core.fingerprint(
            (run.BASE / path).read_text()
        )
    return data


async def main():
    with (
        patch.object(run, "ROOT", ROOT),
        patch.object(run, "CASES", fresh_tasks.CASES),
        patch.object(controls, "CONTROL", fresh_controls.CONTROL),
        patch.object(run, "manifest", manifest),
    ):
        if sys.argv[1:2] != ["live"]:
            await run.main()
            return
        run.demand(sys.argv[1:] == ["live", "--live"], "explicit live gate required")
        run.demand((ROOT / "manifest.json").is_file(), "prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.collective_runtime.fresh",
                str(i),
                "--live",
            )
            return await p.wait()

        codes = await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))
        run.demand(not any(codes), str(codes))


if __name__ == "__main__":
    asyncio.run(main())
