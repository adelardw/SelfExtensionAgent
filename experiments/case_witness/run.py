"""Fresh release functions, two blocks, one external check panel per target."""

import asyncio
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.branch_trial import run as base

from . import tasks

d, r = base.d, base.r
DATA = Path(__file__).resolve().parent / "trial"
ARMS = ("previous", "fixed", "recursive")
CASES = {f"{k}{i}": v for i in range(2) for k, v in tasks.CASES.items()}
PUBLIC = {}
for repo, examples in tasks.PUBLIC.items():
    # Fixed control gets the first two IDs after a precommitted permutation.
    items = list(examples.values())
    random.Random("case-witness-v1/" + repo).shuffle(items)
    PUBLIC[repo] = {str(i): item for i, item in enumerate(items)}


class Lab(r.repair.Lab):
    @property
    def public_case_examples(self):
        return {"public": PUBLIC.get(self.project.repo, {})}


def settings(arm, model):
    return {
        **base.settings("recursive", model),
        "swarm_hypothesis_game": True,
        "swarm_case_witness": {"previous": False, "fixed": "fixed", "recursive": True}[
            arm
        ],
    }


def piece(c, text):
    left, _, _, right = c.parts()
    if not text.startswith(left) or not text.endswith(right):
        return ""
    return text[len(left) : len(text) - len(right)]


def manifest():
    m = base.manifest()
    for path in (Path(__file__), Path(tasks.__file__)):
        m["scripts"][str(path.relative_to(DATA.parents[1]))] = r.field.core.fingerprint(
            path.read_text()
        )
    m["public"] = r.field.core.fingerprint(PUBLIC)
    m["criterion"] = (
        "Paired complete blocks. Treat the eight Python releases as clusters across models and repeats. "
        "Require exact two-sided sign p<.025 per contrast vs previous AND fixed, strictly positive "
        "delivery by model, Python domain and block against both. Lean negative control excluded from primary. "
        "All assignments retained, no repeats on failure. Two planned repeats. Secondary costs and misses."
    )
    return m


@contextmanager
def inputs():
    with (
        patch.multiple(
            d,
            DATA=DATA,
            ARMS=ARMS,
            CASES=CASES,
            SETUP={
                c.repo: (c.before, tasks.SETUP[c.repo])
                for c in CASES.values()
                if c.domain != "lean"
            },
            PUBLIC=PUBLIC,
            HIDDEN=tasks.HIDDEN,
            settings=settings,
            manifest=manifest,
            releases=base.releases,
        ),
        patch.multiple(base, PUBLIC=PUBLIC, HIDDEN=tasks.HIDDEN),
        patch.object(r, "grade", base.grade),
        patch.multiple(r.repair, Lab=Lab, piece=piece),
    ):
        yield


async def main():
    args = sys.argv[1:]
    shards = 5
    if args == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.case_witness.run", str(i), "--live"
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
