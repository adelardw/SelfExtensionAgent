"""Second, disjoint assignment. Queue caps are evaluated on complete paired logs."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.field_trial.analysis import sign_test

from . import run, score

ROOT = run.HERE / "concise"
OUTPUT = ROOT / "runs"
SEED = "compact-queue-02"
PRIMARY = 1_000_000  # nanodollars per four tasks
CAPS = [250_000, 500_000, 750_000, PRIMARY, 1_500_000, 2_000_000, 4_000_000]
PROTOCOL = (
    "64 previously unassigned tasks, 4 blocks of 16. Strict solved criterion and paired "
    "task sign test as before. Separately measure economic throughput by offline truncation: "
    "16 disjoint queues of 4, alternating starting dataset. For each model and arm stop before "
    "first cumulative cost above USD .001, charge failures; no skipping or reordering. "
    "Require strictly more completions by model, block and dataset and two-sided sign p<.05 "
    "on per-queue deltas summed over models. Other caps descriptive. No retries."
)


def spec_for(selected, excluded, discarded):
    spec = run.manifest(selected, excluded, discarded)
    spec.update(seed=SEED, protocol=PROTOCOL, caps=CAPS, primary=PRIMARY)
    for p in (Path(__file__), Path(score.__file__), run.OUTPUT / "manifest.json"):
        spec["scripts"][str(p.relative_to(run.HERE.parent))] = run.fingerprint(
            p.read_text()
        )
    return json.loads(json.dumps(spec))


async def freeze():
    if OUTPUT.exists():
        raise ValueError("Create a new trial directory")
    pool = run.cases()
    prior = run.load(run.OUTPUT / "manifest.json")
    reserved = set(prior["tasks"]) | set(prior["discarded"])
    excluded, picked, discarded = {}, [], {}
    for n, used in run.task_pool():
        eligible = []
        used.update(int(k.split("_")[1]) for k in reserved if pool[k][0] == n)
        excluded[n] = sorted(used)
        for k in sorted(pool, key=lambda x: run.fingerprint([SEED, x])):
            dataset, r = pool[k]
            if dataset != n or int(k.split("_")[1]) in used or r["atol"]:
                continue
            if len(r["plus_input"]) < 50 or not run.example(r):
                continue
            case = run.make_case(n, r)
            if (
                len(case.goal().encode()) > 6000
                or len(case.independent.encode()) > 800000
            ):
                discarded[k] = "size"
                continue
            ref = {"solution.py": r["prompt"] + r["canonical_solution"]}
            if not (await run.grade(case, ref, True))["ok"]:
                discarded[k] = "reference failed independent evaluator"
                continue
            eligible.append(k)
            if len(eligible) == 32:
                break
        if len(eligible) != 32:
            raise ValueError(n)
        picked.append(eligible)
    selected = []
    for i, pair in enumerate(zip(*picked, strict=True)):
        selected.extend(pair[::-1] if i // 2 % 2 else pair)
    spec = spec_for(selected, excluded, discarded)
    OUTPUT.mkdir()
    run.save(OUTPUT / "manifest.json", spec)
    print("prepared", len(selected), "discarded", discarded)


def frozen():
    spec = run.load(OUTPUT / "manifest.json")
    tasks = list(spec["tasks"])
    if len(tasks) != 64 or spec != spec_for(tasks, spec["excluded"], spec["discarded"]):
        raise ValueError("Trial drift")
    return spec


async def live():
    spec, pool = frozen(), run.cases()
    gate = asyncio.Semaphore(6)

    async def submit(job):
        async with gate:
            if not run.path(job).exists():
                await run.attempt(job, run.make_case(*pool[job[1]]))

    with patch.object(run, "OUTPUT", OUTPUT):
        for block in range(4):
            await asyncio.gather(*(submit(j) for j in spec["jobs"] if j[0] == block))


def prefix(rows, cap):
    remaining = cap
    for row in rows:
        charge = round(row["cost"] * 1_000_000_000)
        if charge < 0:
            raise ValueError("Negative cost")
        if charge > remaining:
            return
        remaining -= charge
        yield row


def throughput(rows, tasks, cap):
    index = {(r["case"], r["model"], r["arm"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(tasks) * 4 or len(tasks) % 4:
        raise ValueError("Incomplete paired queues")
    selected = []
    margins = []
    for i in range(0, len(tasks), 4):
        margin = 0
        for model in run.MODELS:
            for arm in run.ARMS:
                group = [index[k, model, arm] for k in tasks[i : i + 4]]
                kept = {r["case"] for r in prefix(group, cap)}
                for r in group:
                    solved = r["solved"] and r["case"] in kept
                    selected.append(dict(r, solved=solved, counted=r["case"] in kept))
                    margin += int(solved) * (1 if arm == "direct" else -1)
        margins.append(margin)

    def totals(group):
        return {
            arm: sum(r["solved"] for r in group if r["arm"] == arm) for arm in run.ARMS
        }

    splits = {
        key: {
            str(value): totals([r for r in selected if r[key] == value])
            for value in sorted({r[key] for r in rows})
        }
        for key in ("block", "dataset", "model")
    }
    p = sign_test(margins)
    metered = not any(r["cost_estimated"] or r["failed_requests"] for r in rows)
    return {
        "solved": totals(selected),
        "within_prefix": {
            a: sum(r["counted"] for r in selected if r["arm"] == a) for a in run.ARMS
        },
        "splits": splits,
        "queue_deltas": margins,
        "p": p,
        "metered": metered,
        "criterion": metered
        and p < 0.05
        and all(
            t["direct"] > t["base"] for split in splits.values() for t in split.values()
        ),
    }


async def report():
    spec = frozen()
    result = await score.score(spec, OUTPUT)
    result["primary_nanodollars"] = PRIMARY
    result["throughput"] = {
        cap: throughput(result["rows"], list(spec["tasks"]), cap) for cap in CAPS
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run({"freeze": freeze, "live": live, "report": report}[sys.argv[1]]())
