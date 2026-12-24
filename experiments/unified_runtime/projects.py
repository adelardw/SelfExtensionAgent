"""Fresh small multi-file builds. Real owner model, no replay, identical public suites."""

import asyncio
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.compact_policy import run
from experiments.hierarchical import run as lab
from src.coding.harness import CodingHarness, Workspace
from src.coding.workflows import automatic_swarm

OUT = Path(__file__).parent / "projects"
TASKS = {
    "events": {
        "task": """Implement two Python modules. In ranges.py implement union(spans) for a one-pass iterable of half-open integer intervals, discard intervals with end <= start, sort and merge touching or overlapping spans into a list of tuples. In usage.py implement occupied(rows, lo, hi). For a stream of (user,start,end), clip to [lo,hi) and compute the total occupied duration per user, omitting zero totals. Import union from ranges. No global mutable state.""",
        "modules": {
            "ranges": [
                "from ranges import union\nassert union([(3,7),(1,4)]) == [(1,7)]"
            ],
            "usage": [
                "from usage import occupied\nassert occupied([('A',1,5),('A',2,7)],0,6)=={'A':5}"
            ],
        },
        "hidden": """from ranges import union
from usage import occupied
assert union(iter([]))==[] and union([(0,2),(4,6),(2,4),(3,3),(8,7)])==[(0,6)]
assert occupied(iter([('x',1,2),('y',3,6),('x',1,4),('z',0,1),('z',9,8)]),1,5)=={'x':3,'y':2}
assert occupied([('a',0,4)],3,3)=={}
""",
    },
    "ranking": {
        "task": """Implement two Python modules. In ties.py implement blocks(rows) for a one-pass iterable of (score, binary label) returning a list of (score, positives, total) in descending score order, grouping ties. In ranking.py implement average_precision(rows) using blocks from ties. Return sum over distinct score thresholds of precision times increase in recall, starting at recall 0. No positives gives 0. Do not mutate input. Use only stdlib.""",
        "modules": {
            "ties": [
                "from ties import blocks\nassert blocks([(1,0),(2,1)])==[(2,1,1),(1,0,1)]"
            ],
            "ranking": [
                "from ranking import average_precision\nassert average_precision([(2,1),(1,0)])==1"
            ],
        },
        "hidden": """from ties import blocks
from ranking import average_precision
assert blocks(iter([(1,0),(1,1),(2,0),(2,1),(2,1)]))==[(2,2,3),(1,1,2)]
assert average_precision(iter([]))==0
assert average_precision([(2,0)])==0
assert abs(average_precision(iter([(2,0),(1,1),(2,1)]))-7/12)<1e-9
assert abs(average_precision([(1,1),(2,1),(2,0)])-7/12)<1e-9
""",
    },
}

PROMPT = (
    "Implement the requested files. Use write once per module, then check any missing "
    "required suites and finish. For corrections use edit. Absolute sibling imports. "
    "Only imports and function definitions at module level. No external actions."
)


class Lab(lab.Lab):
    async def overview(self):
        return {
            "paths": sorted(self.files()),
            "writable": [k + ".py" for k in self.case["modules"]],
        }

    async def execute(self, name, args, readonly=False):
        if (
            name == "edit"
            and self.owner_id == "main"
            and args.get("path") in {x + ".py" for x in self.case["modules"]}
            and "changes" not in args
        ):
            return await Workspace.execute(self, name, args, readonly)
        return await super().execute(name, args, readonly)


def settings(case, model, infer):
    cfg = lab.config(case, model, "shared")
    cfg.pop("swarm_steps")
    cfg.update(
        swarm_infer_steps=infer,
        bounded_build=False,
        max_turns=16,
        max_wall_seconds=150,
        max_cost_usd=0.01,
        max_total_tokens=48000,
        checks={n: ["python3", f"test_{n}.py"] for n in case["modules"]},
    )
    cfg["orchestration"]["allocation"]["max_model_calls"] = 16
    return automatic_swarm(cfg)


def manifest():
    run.require_integrity()
    jobs = []
    for i, k in enumerate(TASKS):
        for m, model in enumerate(run.MODELS):
            for bit in (0, 1):
                infer = bool((bit + i + m) % 2)
                jobs.append([k, m, infer, settings(TASKS[k], model, infer)])
    return json.loads(
        json.dumps(
            {
                "runtime": run.fingerprint(run.source_hashes()),
                "script": run.fingerprint(Path(__file__).read_text()),
                "grader": run.fingerprint(Path(lab.__file__).read_text()),
                "jobs": jobs,
            }
        )
    )


async def attempt(job):
    key, m, infer, cfg = job
    case = TASKS[key]
    stem = f"{key}-{m}-{int(infer)}"
    dst = OUT / f"{stem}.json"
    dst.with_suffix(".started").touch(exist_ok=False)
    model = run.TrialModel(cfg, asyncio.Semaphore(1))
    with TemporaryDirectory() as td, run.run_context.request_scope(stem, "test"):
        root = Path(td).resolve()
        run.hitl.set_work_mode("auto")
        for name, tests in case["modules"].items():
            (root / f"test_{name}.py").write_text("\n".join(tests))

        def factory(*args):
            ws = Lab(*args)
            ws.case = {"modules": case["modules"]}
            return ws

        engine = CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        result = {}
        error = ""
        start = time.monotonic()
        try:
            result = await engine.run(case["task"], reasoning="low", session_id="solve")
        except Exception as exc:  # noqa: BLE001 - record every assigned outcome
            error = type(exc).__name__
        run.save(
            dst,
            {
                "job": job[:3],
                "answer": engine.workspace.answer(),
                "error": error,
                "seconds": time.monotonic() - start,
                "status": result.get("status"),
                "admitted": model.admissions,
                "used": model.usage(),
                "problems": model.problems,
                "passed": result.get("checks_passed", []),
                "runtime": result.get("swarm_runtime"),
                "events": [e["kind"] for e in result.get("swarm_search", [])],
            },
        )
        print(stem, result.get("status"), error, len(model.admissions), flush=True)


async def main(action):
    if action == "freeze":
        OUT.mkdir()
        run.save(OUT / "manifest.json", manifest())
        return
    spec = run.load(OUT / "manifest.json")
    if manifest() != spec:
        raise ValueError("configuration drift")
    if action == "live":
        for i in range(0, len(spec["jobs"]), 2):
            await asyncio.gather(*(attempt(j) for j in spec["jobs"][i : i + 2]))
        return
    if action != "report":
        raise ValueError(action)
    rows = []
    for key, m, infer, cfg in spec["jobs"]:
        r = run.load(OUT / f"{key}-{m}-{int(infer)}.json")
        if r["job"] != [key, m, infer]:
            raise ValueError("assignment")
        raw = await lab.grade(TASKS[key], r["answer"])
        usage = r["used"]
        within = (
            usage["tokens"] <= cfg["max_total_tokens"]
            and usage["cost"] <= cfg["max_cost_usd"]
            and max(len(r["admitted"]), usage["calls"]) <= 16
            and r["seconds"] <= cfg["max_wall_seconds"]
        )
        ready = (
            not r["error"]
            and r["status"] == "done"
            and within
            and set(r["passed"]) == set(cfg["required_checks"])
        )
        rt = r["runtime"] or {}
        rows.append(
            {
                "job": r["job"],
                "solved": bool(ready and raw["ok"]),
                "hidden": raw["ok"],
                "done": r["status"] == "done",
                "within": within,
                "calls": usage["calls"],
                "cost": usage["cost"],
                "helpers": len(set(r["admitted"]) - {"main"}),
                "hierarchy": rt.get("hierarchy"),
                "returned": rt.get("returned_edges"),
                "stages": r["events"].count("hierarchy-stage"),
                "hash": run.fingerprint(r),
            }
        )
    print(json.dumps(rows, indent=2))
    run.save(OUT / "report.json", rows)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
