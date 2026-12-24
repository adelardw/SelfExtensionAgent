"""Two exploratory smoke tests on the remaining unsolved component after changing prefetch."""

import argparse
import asyncio
import json
from pathlib import Path

from . import followup, run
from .audit import audit

OUT = run.ROOT / "focus"


async def execute(live, score):
    spec = followup.make_spec()
    spec["plan"] = [job for job in spec["plan"] if job[1] == "jinja2"]
    spec["usd_cap"] = len(spec["plan"]) * spec["config"]["evolved"]["max_cost_usd"]
    spec["script"] = run.digest(Path(__file__).read_bytes())
    original = run.RUNS
    try:
        run.RUNS = OUT / "runs"
        run.RUNS.mkdir(exist_ok=True, parents=True)
        path = OUT / "manifest.json"
        if (live or score) and not path.exists():
            raise ValueError("First freeze the inputs")
        followup.lock(path, spec)
        print(len(spec["plan"]), "fresh attempts", spec["usd_cap"], "USD", flush=True)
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
            cfg = spec["config"]["evolved"]
            rows = []
            scores = []
            for job in spec["plan"]:
                row = json.loads(run.cell(*job).read_bytes())
                u = row["usage"]
                if (
                    job != [row["rep"], row["case"], row["arm"]]
                    or row["sha"] != run.digest(row["source"].encode())
                    or u["model"] != cfg["model"]
                    or set(u["endpoints_used"]) - {"PrimeIntellect"}
                    or max(row["admitted"], u["calls"])
                    > cfg["orchestration"]["allocation"]["max_model_calls"]
                    or u["tokens"] > cfg["max_total_tokens"]
                    or u["cost"] > cfg["max_cost_usd"]
                    or row["seconds"] > cfg["max_wall_seconds"]
                ):
                    raise ValueError("Invalid trial")
                verdict = await run.grade(row["case"], row["source"], False)
                scores.append(
                    {
                        "job": job,
                        "accepted": verdict["ok"],
                        "passed": verdict["ok"]
                        and row["public"]
                        and row["status"] == "done",
                        "metrics": None,
                        "axioms": None,
                    }
                )
                rows.append({**row, **scores[-1]})
            followup.lock(OUT / "scores.json", scores)
            report = {
                "evolved": followup.summarize(rows)["arms"]["evolved"],
                "sha256": {
                    f.name: run.digest(f.read_bytes())
                    for f in [
                        path,
                        OUT / "scores.json",
                        *(run.cell(*j) for j in spec["plan"]),
                    ]
                },
            }
            followup.lock(OUT / "summary.json", report)
            print(report["evolved"])
            await audit(OUT)
    finally:
        run.RUNS = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    asyncio.run(execute(args.live, args.score))
