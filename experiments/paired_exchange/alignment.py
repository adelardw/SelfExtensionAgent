"""Fresh disjoint targets. Same instruction within each pair, only representation changes."""

import asyncio
import itertools
import random
import sys
from pathlib import Path
from unittest.mock import patch

from . import channels as c
from . import run as r

DATA = r.ROOT / "alignment"
SYSTEM = """Two programs A and B have been evaluated on the same six tests, numbered 0 through 5. For each test in order output 0 if A passed, 1 if B passed, 2 if neither passed. They cannot both pass. Return the concatenated six digits in field code. The evidence is either two lists of zero-based failed test indices or an ordered table of outcomes. Example: A passes and B fails on the first test, so the first digit is 0."""
ARMS = ("sets", "table")


def design():
    rng = random.Random(63170)
    old = set(c.design()[0])
    space = [
        "".join(x)
        for x in itertools.product("012", repeat=6)
        if x.count("0") == x.count("1")
        and set(x) == set("012")
        and "".join(x) not in old
    ]
    targets = rng.sample(space, 16)
    jobs = []
    for j in range(len(targets)):
        for i in range(len(r.MODELS)):
            order = list(ARMS)
            rng.shuffle(order)
            jobs.append((j, i, order))
    rng.shuffle(jobs)
    return targets, jobs


def align(failed, n):
    """Align comparable test sets by index. Works for any number of candidates."""
    universe = set(range(n))
    if not failed or n <= 0 or any(not set(s) <= universe for s in failed.values()):
        raise ValueError("invalid test universe")
    return [
        {
            actor: "fail" if i in failures else "pass"
            for actor, failures in failed.items()
        }
        for i in range(n)
    ]


async def packets(target):
    evidence = (await c.packets(target))["central"]
    rows = align({"A": evidence["failed_A"], "B": evidence["failed_B"]}, 6)
    return {"sets": evidence, "table": {"ordered_tests": rows}}


async def main():
    targets, jobs = design()
    DATA.mkdir(exist_ok=True)
    for x in targets:
        await packets(x)
    manifest = {
        "tasks": targets,
        "jobs": jobs,
        "config": c.CFG,
        "models": r.MODELS,
        "code": r.manifest()["code"],
        "scripts": {
            **r.manifest()["scripts"],
            "channels": r.digest(Path(c.__file__).read_text()),
            "alignment": r.digest(Path(__file__).read_text()),
        },
        "criterion": "Two representations of identical observations. One frozen low-effort request each, 60s. Exact full-string paired difference by task. No retries. Report deterministic solver separately.",
    }
    r.freeze(DATA / "manifest.json", manifest)
    if sys.argv[1:] == ["prepare"]:
        return
    if sys.argv[1:] != ["live", "--live"]:
        raise ValueError("prepare or live --live")
    sem = asyncio.Semaphore(5)

    async def block(j, i, order):
        async with sem:
            path = DATA / f"{j}-{i}.json"
            path.with_suffix(".started").touch(exist_ok=False)
            choices = await packets(targets[j])
            answers = {a: await c.query(r.MODELS[i], choices[a]) for a in order}
            r.freeze(path, answers)
            print(j, i, [a for a in order if answers[a]["error"]], flush=True)

    with patch.object(c, "SYSTEM", SYSTEM):
        await asyncio.gather(*(block(*j) for j in jobs))


if __name__ == "__main__":
    asyncio.run(main())
