"""One independent repetition on the revised harness. Stop if already attempted."""

import argparse
import asyncio
from unittest.mock import patch

from . import rescore, run

ROOT = run.ROOT / "repeat"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=(*run.CASES, "score", "freeze"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with run.fixtures():
        if run.inspect()["status"] != "verified" or not __debug__:
            raise RuntimeError("integrity")
        prior = run.json.loads((run.ROOT / "manifest.json").read_bytes())
        assert prior["tasks"] == {k: run.base.contract(k) for k in run.CASES}
        assert prior["config"] == {a: run.settings(a) for a in run.ARMS}
        assert prior["script"] == run.fingerprint(
            [run.Path(run.__file__).read_text(), (run.ROOT / "projects.py").read_text()]
        )
        assert prior["prompt"] == run.PROMPT
        revision = prior | {
            "sources": run.fingerprint(run.source_hashes()),
            "repetition": run.fingerprint(
                [run.Path(__file__).read_text(), run.Path(rescore.__file__).read_text()]
            ),
            "order": {k: v[::-1] for k, v in prior["order"].items()},
        }
        run.freeze(ROOT / "manifest.json", revision)
        with patch.object(run, "ROOT", ROOT):
            if args.case == "score":
                await rescore.rescore()
            elif args.live:
                for arm in revision["order"][args.case]:
                    await run.live(args.case, arm, revision)


if __name__ == "__main__":
    asyncio.run(main())
