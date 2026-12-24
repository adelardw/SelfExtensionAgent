"""Fresh paired assignments on all 21 archived targets. No cherry-picking."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.branch_composition import run as third
from experiments.branch_resume import run as second
from experiments.branch_trial import run as first

d = first.d
r = first.r
DATA = Path(__file__).resolve().parent / "trial"
SUITES = (first, second, third)
CASES = {name: c for suite in SUITES for name, c in suite.CASES.items()}
ARMS = ("previous", "recursive")
FROZEN_SETTINGS = first.settings
FROZEN_GRADE = first.grade
FROZEN_MANIFEST = first.manifest


def settings(arm, model):
    return {
        **FROZEN_SETTINGS("recursive", model),
        "swarm_hypothesis_game": arm == "recursive",
    }


def manifest():
    m = FROZEN_MANIFEST()
    for path in (Path(__file__), Path(second.__file__), Path(third.__file__)):
        m["scripts"][str(path.relative_to(DATA.parents[1]))] = r.field.core.fingerprint(
            path.read_text()
        )
    m["criterion"] = (
        "Paired replication, all 21 previous targets. Positive delivery delta in every domain and model, "
        "exact two-sided sign p<.05 clustered by release. All assignments count. "
        "Secondary: repeat, unknown, gain, unique coverage, cost. No post-selection by activation."
    )
    return m


@contextmanager
def inputs():
    # The same release can supply different functions and checks. Each child
    # process has just one active assignment. Never mix their public graders.
    registry = {
        id(c): (suite.setup(), suite.PUBLIC, suite.HIDDEN)
        for suite in SUITES
        for c in suite.CASES.values()
    }

    async def grade(c, body, root, full):
        setup, public, hidden = registry[id(c)]
        with (
            patch.object(r, "SETUP", setup),
            patch.multiple(first, PUBLIC=public, HIDDEN=hidden),
        ):
            return await FROZEN_GRADE(c, body, root, full)

    with (
        patch.multiple(
            d,
            DATA=DATA,
            CASES=CASES,
            ARMS=ARMS,
            settings=settings,
            manifest=manifest,
            releases=first.releases,
        ),
        patch.object(r, "grade", grade),
    ):
        yield


async def main():
    args = sys.argv[1:]
    shards = 6
    if args == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.hypothesis_game.run",
                str(i),
                "--live",
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(shards)))):
            raise RuntimeError("incomplete trial")
    elif len(args) == 2 and args[0] in map(str, range(shards)) and args[1] == "--live":
        with inputs(), d.study():
            path = DATA / "manifest.json"
            if not path.exists():
                raise RuntimeError("prepare first")
            r.field.core.freeze(path, manifest())
            for job in [j for i in range(len(CASES)) for j in r.base.jobs(i)][
                int(args[0]) :: shards
            ]:
                await r.repair.live(*job)
    elif args in (["prepare"], ["score"]):
        with inputs():
            await d.main()
    else:
        raise ValueError("prepare, live --live or score")


if __name__ == "__main__":
    asyncio.run(main())
