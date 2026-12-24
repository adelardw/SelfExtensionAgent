"""Fresh, post-hoc runs after the grounding changes. No reuse of solutions or test feedback."""

import argparse
import asyncio
import json
from pathlib import Path

from . import run
from .analyze import summarize

OUT = run.ROOT / "followup"


def make_spec():
    v1 = json.loads((run.ROOT / "manifest.json").read_bytes())
    spec = run.spec()
    if any(v != spec[k] for k, v in v1.items() if k not in {"runner", "harness"}):
        raise ValueError("An input, runner source file or resource limit changed")
    spec["plan"] = [job for job in spec["plan"] if job[2] == "evolved"]
    spec["usd_cap"] = round(
        len(spec["plan"]) * spec["config"]["evolved"]["max_cost_usd"], 6
    )
    spec["script"] = run.digest(Path(__file__).read_bytes())
    spec["post_hoc"] = True
    return spec


def lock(file, data):
    if file.exists():
        if json.loads(file.read_bytes()) != data:
            raise ValueError(f"{file.name} mismatch")
    else:
        run.tt.save(file, data)


async def main(live, score):
    previous = run.RUNS
    try:
        run.RUNS = OUT / "runs"
        run.RUNS.mkdir(exist_ok=True, parents=True)
        spec = make_spec()
        manifest = OUT / "manifest.json"
        if (live or score) and not manifest.exists():
            raise ValueError("Freeze the design first")
        lock(manifest, spec)
        print(
            len(spec["plan"]), "fresh attempts", spec["usd_cap"], "USD cap", flush=True
        )
        if live:
            slots = asyncio.Semaphore(2)
            for job in spec["plan"]:
                row = await run.trial(job, spec, slots)
                if row is not None:
                    failures = [p[2] for p in row["problems"]]
                    if row["status"] == "exception" or any(
                        s in (401, 402, 403, 404) for s in failures
                    ):
                        raise RuntimeError("Fatal trial failure")
                    if 429 in failures or 503 in failures:
                        await asyncio.sleep(45)
        if score:
            rows = [json.loads(run.cell(*job).read_bytes()) for job in spec["plan"]]
            grades = []
            for row, job in zip(rows, spec["plan"], strict=True):
                usage = row["usage"]
                cfg = spec["config"]["evolved"]
                if (
                    job != [row["rep"], row["case"], row["arm"]]
                    or row["sha"] != run.digest(row["source"].encode())
                    or usage["model"] != cfg["model"]
                    or set(usage["endpoints_used"]) - {"PrimeIntellect"}
                    or max(row["admitted"], usage["calls"])
                    > cfg["orchestration"]["allocation"]["max_model_calls"]
                    or usage["tokens"] > cfg["max_total_tokens"]
                    or usage["cost"] > cfg["max_cost_usd"]
                    or row["seconds"] > cfg["max_wall_seconds"]
                ):
                    raise ValueError("Mismatched job or resources")
                result = await run.grade(row["case"], row["source"], False)
                grade = {
                    "job": job,
                    "accepted": result["ok"],
                    "metrics": result.get("metrics"),
                    "axioms": result.get("axioms"),
                    "passed": result["ok"]
                    and row["public"]
                    and row["status"] == "done",
                }
                grades.append(grade)
                row.update(grade)
            lock(OUT / "scores.json", grades)
            stats = summarize(rows)
            report = {
                "evolved": stats["arms"]["evolved"],
                "tasks": {k: v["evolved"] for k, v in stats["tasks"].items()},
                "sha256": {
                    p.name: run.digest(p.read_bytes())
                    for p in [
                        manifest,
                        OUT / "scores.json",
                        *(run.cell(*j) for j in spec["plan"]),
                    ]
                },
            }
            lock(OUT / "summary.json", report)
            print(report["tasks"], report["evolved"])
    finally:
        run.RUNS = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.live, args.score))
