"""Confirmatory online request limit. No access to grades until every queue is closed."""

import asyncio
import json
import sys
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

from experiments.field_trial.analysis import sign_test

from . import queue, run, score

PRIOR = queue.OUTPUT
ROOT = run.HERE / "quota"
OUTPUT = ROOT / "runs"
SEED = "compact-quota-03"
QUOTA = 6
PROTOCOL = (
    "16 disjoint queues, four tasks per queue, six total live admissions per arm/model/queue. "
    "Order shared. Debit every admitted request, no retries. Unstarted tasks count as losses "
    "for their arm. Same strict endpoint as the first trial. Positive delta required on each "
    "block, model, dataset plus exact two-sided sign p<.05 on per-queue deltas summed over models. "
    "Secondary: public+independent correctness of files regardless of completion status."
)
remaining = ContextVar("remaining")


class Limited(run.Model):
    async def _request(self, *args, **kwargs):
        if len(self.admissions) >= remaining.get():
            raise run.BudgetExceeded("queue exhausted")
        return await super()._request(*args, **kwargs)


def spec_for(selected, excluded, discarded):
    spec = run.manifest(selected, excluded, discarded)
    spec.update(seed=SEED, protocol=PROTOCOL, quota=QUOTA)
    for p in (
        Path(__file__),
        Path(queue.__file__),
        Path(score.__file__),
        run.OUTPUT / "manifest.json",
        PRIOR / "manifest.json",
    ):
        spec["scripts"][str(p.relative_to(run.HERE.parent))] = run.fingerprint(
            p.read_text()
        )
    return json.loads(json.dumps(spec))


async def freeze():
    ROOT.mkdir(exist_ok=True)
    prior = queue.frozen()
    pool = run.cases()
    used = list(run.task_pool())
    for name, ids in used:
        ids.update(
            int(k.split("_")[1])
            for k in (*prior["tasks"], *prior["discarded"])
            if pool[k][0] == name
        )

    # Reuse the second trial's task selector with new seed and exclusions.
    def prepare(*args):
        return spec_for(*args)

    with (
        patch.object(run, "task_pool", return_value=used),
        patch.multiple(queue, SEED=SEED, OUTPUT=OUTPUT, spec_for=prepare),
    ):
        await queue.freeze()


def frozen():
    spec = run.load(OUTPUT / "manifest.json")
    tasks = list(spec["tasks"])
    if len(tasks) != 64 or spec != spec_for(tasks, spec["excluded"], spec["discarded"]):
        raise ValueError("Trial drift")
    for d in (run.OUTPUT, queue.OUTPUT):
        if set(tasks) & set(run.load(d / "manifest.json")["tasks"]):
            raise ValueError("Duplicate task")
    return spec


def groups(spec):
    jobs = spec["jobs"]
    for i in range(0, len(jobs), 16):
        for m in range(2):
            for a in range(2):
                arm = run.ARMS[(i // 16 + m + a) % 2]
                yield [j for j in jobs[i : i + 16] if j[2:] == [m, arm]]


def debit(left, row):
    used = max(len(row["admitted"]), row["usage"]["calls"])
    if used > left or row["job"][2] not in range(2):
        raise ValueError("Request cap breached")
    if (left == 0) != (row["status"] == "not_started"):
        raise ValueError("Invalid omission")
    return left - used


async def live():
    spec, pool = frozen(), run.cases()
    gate = asyncio.Semaphore(6)

    async def execute(group):
        left = QUOTA
        async with gate:
            for job in group:
                p = run.path(job)
                if not p.exists():
                    if left:
                        remaining.set(left)
                        await run.attempt(job, run.make_case(*pool[job[1]]))
                    else:
                        p.with_suffix(".started").touch(exist_ok=False)
                        run.save(
                            p,
                            {
                                "job": job,
                                "model": run.MODELS[job[2]],
                                "error": "",
                                "seconds": 0,
                                "status": "not_started",
                                "reason": "queue_exhausted",
                                "registered": False,
                                "answer": {},
                                "usage": {
                                    "calls": 0,
                                    "tokens": 0,
                                    "cost": 0,
                                    "cost_estimated": False,
                                    "failed_requests": 0,
                                },
                                "admitted": [],
                                "problems": [],
                                "peak": 0,
                                "events": [],
                            },
                        )
                left = debit(left, run.load(p))

    with patch.multiple(run, OUTPUT=OUTPUT, Model=Limited):
        await asyncio.gather(*(execute(group) for group in groups(spec)))


def compare(rows, tasks, metric):
    def delta(group):
        return sum((1 if r["arm"] == "direct" else -1) * int(r[metric]) for r in group)

    margins = [
        delta([r for r in rows if r["case"] in tasks[i : i + 4]])
        for i in range(0, len(tasks), 4)
    ]
    p = sign_test(margins)
    splits = {
        key: {
            str(v): delta([r for r in rows if r[key] == v])
            for v in sorted({r[key] for r in rows})
        }
        for key in ("model", "dataset", "block")
    }
    return {
        "margins": margins,
        "p": p,
        "deltas": splits,
        "criterion": p < 0.05
        and all(x > 0 for g in splits.values() for x in g.values()),
    }


async def report():
    spec = frozen()
    for group in groups(spec):
        left = QUOTA
        for job in group:
            data = run.load(OUTPUT / run.path(job).name)
            left = debit(left, data)
            if data["status"] == "not_started" and (
                data["answer"] or data["usage"]["cost"]
            ):
                raise ValueError("Invalid unstarted record")
    result = await score.score(spec, OUTPUT)
    rows = result["rows"]
    for name in ("solved", "hidden"):
        result[name] = compare(rows, list(spec["tasks"]), name)
    result["unstarted"] = {
        a: sum(r["status"] == "not_started" and r["arm"] == a for r in rows)
        for a in run.ARMS
    }
    result["criterion"] = result["solved"]["criterion"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run({"freeze": freeze, "live": live, "report": report}[sys.argv[1]]())
