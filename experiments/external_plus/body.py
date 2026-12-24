"""Re-run the same releases with the body edit protocol. No pooling."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import releases as base
from .releases import CASES, field, jobs, repair, sources

ROOT = Path(__file__).parent.resolve() / "body"
ARMS = ("solo", "span", "recursive")


_baseline = base.settings


def settings(arm, model):
    return {
        **_baseline("solo" if arm == "solo" else "recursive", model),
        "repair_paging": True,
        "repair_body": arm != "span",
    }


def study():
    from contextlib import ExitStack

    stack = ExitStack()
    for k, v in (("ROOT", ROOT), ("ARMS", ARMS), ("settings", settings)):
        stack.enter_context(patch.object(base, k, v))
    stack.enter_context(base.study())
    return stack


def manifest():
    frozen = base.manifest()
    frozen["scripts"]["external_plus/body.py"] = field.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Repeated tasks for diagnosis. The only change for the two recursive arms is repair_body. Solo also receives body edits. All jobs count, no repeated attempts."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                print(c.repo, sources.prepare(c.repo), flush=True)
            await repair.controls()
            field.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").is_file():
            raise ValueError("prepare first")
        field.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await repair.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("--live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.external_plus.body",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(4)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(4)):
            for job in [j for i in range(len(CASES)) for j in jobs(i)][
                int(args[0]) :: 4
            ]:
                await repair.live(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
