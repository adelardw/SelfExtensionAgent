"""Isolated repeat with the same models, tools, caps and scorer. Never re-open initial trials."""

import argparse
import asyncio
from unittest.mock import patch

from . import analysis, controls, held, run, sources

ROOT = run.ROOT / "repeat"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    with (
        patch.dict(sources.SOURCES, held.EXTRA),
        patch.dict(run.CASES, held.CASES, clear=True),
        patch.object(controls, "CONTROL", held.CONTROL),
        patch.object(run, "RESULTS", ROOT / "runs"),
        patch.object(analysis, "ROOT", ROOT),
    ):
        if args.action == "prepare":
            for key in {c.repo for c in held.CASES.values()}:
                print(key, sources.prepare(key))
            await controls.check()
        spec = run.manifest()
        for name in ("held", "replicate", "analysis"):
            spec["scripts"][name] = run.core.fingerprint(
                (run.ROOT / (name + ".py")).read_text()
            )
        if args.action != "prepare" and not (ROOT / "manifest.json").exists():
            parser.error("run prepare first")
        run.core.freeze(ROOT / "manifest.json", spec)
        if args.action == "score":
            with patch.object(analysis, "manifest", lambda: spec):
                await analysis.main()
        elif args.action != "prepare":
            if not args.live:
                parser.error("pass --live for paid calls")
            i, j = divmod(int(args.action), 3)
            for job in list(run.jobs(i))[3 * j : 3 * j + 3]:
                await run.run(*job)


if __name__ == "__main__":
    asyncio.run(main())
