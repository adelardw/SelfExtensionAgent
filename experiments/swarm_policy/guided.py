"""Assisted diagnostic only. The decomposition is supplied, all implementation is generated."""

import argparse
import asyncio
from pathlib import Path

from . import followup, repair, run
from .audit import audit

OUT = run.ROOT / "guided"
GUIDANCE = """Follow this engineering plan on your first write.
1. Keep all logic inside install(env). Define a nested runs(rows, attribute=None, default=None, case_sensitive=False)
that captures env. Register this nested callable directly in env.filters. Do not use any decorators or self.
2. Within runs build a getter using the library function from the supplied module with the captured env
and attribute and the keyword default. When attribute is None, the getter is the identity.
3. Group consecutive items with Python itertools.groupby and a comparison key based on the getter.
Compare casefolded strings only in case insensitive mode. Never group via a dictionary or sort.
4. Materialize each group before advancing the iterator. Get its display key from its first original item
using the getter with no case folding. Append a pair with that display key and the original group list.
5. The empty iterator should produce an empty list. Write the single file in one tool call, run public,
then finish if successful. Keep it under 22 lines."""


async def execute(live, score):
    spec = repair.spec_for("jinja2")
    spec["prompt"] += "\n" + GUIDANCE
    spec["script"] = run.digest(Path(__file__).read_bytes())
    original, prompt = run.RUNS, run.PROMPT
    try:
        run.RUNS = OUT / "runs"
        run.RUNS.mkdir(exist_ok=True, parents=True)
        path = OUT / "manifest.json"
        if (live or score) and not path.exists():
            raise ValueError("Freeze the design first")
        followup.lock(path, spec)
        run.PROMPT = spec["prompt"]
        print("attempts", len(spec["plan"]), "cap", spec["usd_cap"], flush=True)
        if live:
            slots = asyncio.Semaphore(2)
            for job in spec["plan"]:
                row = await run.trial(job, spec, slots)
                if row is not None:
                    errors = {p[2] for p in row["problems"]}
                    if row["status"] == "exception" or errors.intersection(
                        {401, 402, 403, 404}
                    ):
                        raise RuntimeError("Fatal trial failure")
                    if errors.intersection({429, 503}):
                        await asyncio.sleep(45)
        if score:
            await repair.grade_runs(OUT, spec)
            await audit(OUT)
    finally:
        run.RUNS, run.PROMPT = original, prompt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    asyncio.run(execute(args.live, args.score))
