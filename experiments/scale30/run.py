"""Fresh paired model comparison, both using the same subject matcher."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.case_witness import run as source

d, r = source.d, source.r
DATA = Path(__file__).resolve().parent / "trial"
MODELS = ("qwen/qwen3.5-9b", "qwen/qwen3-30b-a3b-instruct-2507")
SHARDS = 6


def settings(arm, model):
    return {**source.settings(arm, model), "max_output_usd_per_million": 0.30}


def manifest():
    m = source.manifest()
    m["scripts"]["scale30/run.py"] = r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = (
        "Same tasks, two repeats, all outcomes including provider failures. Compare Qwen3 30B A3B Instruct 2507 "
        "versus Qwen3.5 9B on the current runtime. Primary adaptive examples, all nine task clusters, "
        "two-sided exact sign test on net delivery per release (p<.05), require positive by domain and repeat. "
        "No examples and fixed examples descriptive. No tuning, no retries. Lean included."
    )
    return m


@contextmanager
def inputs():
    with (
        source.inputs(),
        patch.multiple(
            d, DATA=DATA, MODELS=MODELS, settings=settings, manifest=manifest
        ),
        patch.object(r.base, "MODELS", MODELS),
    ):
        yield


async def main():
    args = sys.argv[1:]
    if args == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.scale30.run", str(i), "--live"
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(SHARDS)))):
            raise RuntimeError("incomplete trial")
    elif len(args) == 2 and args[0] in map(str, range(SHARDS)) and args[1] == "--live":
        with inputs(), d.study():
            path = DATA / "manifest.json"
            if not path.exists():
                raise RuntimeError("prepare first")
            r.field.core.freeze(path, manifest())
            schedule = [j for i in range(len(d.CASES)) for j in r.base.jobs(i)]
            for job in schedule[int(args[0]) :: SHARDS]:
                await r.repair.live(*job)
    elif args in (["prepare"], ["score"]):
        with inputs():
            await d.main()
    else:
        raise ValueError("prepare, live --live or score")


if __name__ == "__main__":
    asyncio.run(main())
