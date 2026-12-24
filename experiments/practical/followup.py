"""Exploratory paired follow-up on the two unsuccessful recursive runs."""

import argparse
import asyncio
from unittest.mock import patch

from . import final, projects, rescore, run

CASES = ("graph", "penguins")
ROOT = run.ROOT / "followup"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=(*CASES, "score", "freeze"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if (
        not __debug__
        or run.inspect()["status"] != "verified"
        or any(run.version(k) != v for k, v in run.base.VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    prior = run.json.loads((final.ROOT / "manifest.json").read_bytes())
    with (
        run.fixtures(),
        patch.object(run.base, "SEEDS", final.SEEDS),
        patch.object(projects, "CASES", CASES),
        patch.object(run, "HELD", ()),
    ):
        tasks = {k: run.base.contract(k) for k in CASES}
        assert tasks == {k: prior["tasks"][k] for k in CASES}
        assert prior["config"] == {a: run.settings(a) for a in run.ARMS}
        assert prior["prompt"] == run.PROMPT and prior["seeds"] == list(final.SEEDS)
        spec = prior | {
            "sources": run.fingerprint(run.source_hashes()),
            "scripts": run.fingerprint(
                [
                    run.Path(m.__file__).read_text()
                    for m in (projects, run, rescore, final)
                ]
                + [run.Path(__file__).read_text()]
            ),
            "tasks": tasks,
            "order": {k: prior["order"][k][::-1] for k in CASES},
        }
        run.freeze(ROOT / "manifest.json", spec)
        with patch.object(run, "ROOT", ROOT):
            if args.case == "score":
                await rescore.rescore()
            elif args.live and args.case in CASES:
                for arm in spec["order"][args.case]:
                    await run.live(args.case, arm, spec)


if __name__ == "__main__":
    asyncio.run(main())
