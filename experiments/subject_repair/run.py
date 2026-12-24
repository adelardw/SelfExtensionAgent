"""Post hoc paired diagnosis of two source-selection failures."""

import asyncio
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

from experiments.case_witness import run as first
from src.harness import swarm_evidence

from . import control

d, r = first.d, first.r
DATA = Path(__file__).resolve().parent / "trial"
CASES = {k: c for k, c in first.CASES.items() if k[:-1] in {"group", "norm"}}
ARMS = ("previous", "recursive")
BASE_MANIFEST = first.manifest
BASE_LIVE = r.repair.live


def settings(arm, model):
    return {**first.settings("recursive", model), "trial_subject": arm == "recursive"}


def manifest():
    m = BASE_MANIFEST()
    for path in (Path(__file__), Path(control.__file__)):
        m["scripts"][str(path.relative_to(DATA.parents[1]))] = r.field.core.fingerprint(
            path.read_text()
        )
    m["criterion"] = (
        "Post hoc replication on both tasks without a body proposal in the first series. Both arms use adaptive witnesses. Switch only subject matcher. All assignments count. Descriptive only."
    )
    return m


async def live(name, model, arm):
    context = (
        patch.object(swarm_evidence, "_repair_subject", control._repair_subject)
        if arm == "previous"
        else nullcontext()
    )
    with context:
        await BASE_LIVE(name, model, arm)


@contextmanager
def inputs():
    with (
        patch.multiple(first, DATA=DATA, CASES=CASES, ARMS=ARMS, manifest=manifest),
        first.inputs(),
        patch.object(d, "settings", settings),
        patch.object(r.repair, "live", live),
    ):
        yield


async def main():
    import sys

    args = sys.argv[1:]
    if args == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.subject_repair.run", str(i), "--live"
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(3)))):
            raise RuntimeError("incomplete trial")
    elif len(args) == 2 and args[0] in ("0", "1", "2") and args[1] == "--live":
        with inputs(), d.study():
            path = DATA / "manifest.json"
            if not path.exists():
                raise RuntimeError("prepare first")
            r.field.core.freeze(path, manifest())
            for job in [j for i in range(len(CASES)) for j in r.base.jobs(i)][
                int(args[0]) :: 3
            ]:
                await r.repair.live(*job)
    elif args in (["prepare"], ["score"]):
        with inputs():
            await d.main()
    else:
        raise ValueError("prepare, live --live or score")


if __name__ == "__main__":
    asyncio.run(main())
