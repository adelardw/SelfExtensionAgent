"""Independent grading, intention-to-treat. No access to models here."""

import asyncio
import json
from collections import Counter

from experiments.field_trial.analysis import sign_test
from src.harness.recovery import fingerprint

from . import run


def aggregate(rows):
    by_arm = {}
    for arm in run.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        stats = Counter()
        for r in group:
            stats.update(
                {
                    k: r[k]
                    for k in (
                        "solved",
                        "public",
                        "hidden",
                        "false_done",
                        "within",
                        "direct",
                        "calls",
                        "tokens",
                        "cost",
                        "failed_requests",
                        "cost_estimated",
                        "seconds",
                    )
                }
            )
        stats["n"] = len(group)
        stats["cost"] = round(stats["cost"], 9)
        stats["seconds"] = round(stats["seconds"], 3)
        by_arm[arm] = dict(stats)
    return by_arm


def paired(rows):
    stats = aggregate(rows)

    def delta(k):
        return stats["direct"][k] - stats["base"][k]

    groups = {r["case"] for r in rows}
    margins = {}
    for k in sorted(groups):
        trials = [r for r in rows if r["case"] == k]
        margins[k] = sum(
            (1 if r["arm"] == "direct" else -1) * int(r["solved"]) for r in trials
        )
    assert sum(margins.values()) == delta("solved")
    return {
        "arms": stats,
        "delta": delta("solved"),
        "wins": sum(x > 0 for x in margins.values()),
        "losses": sum(x < 0 for x in margins.values()),
        "ties": sum(x == 0 for x in margins.values()),
        "p": sign_test(margins.values()),
    }


def analysis(rows):
    overall = paired(rows)
    splits = {
        key: {
            str(value): paired([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})
        }
        for key in ["block", "dataset", "model"]
    }
    passed = overall["p"] < 0.05 and all(
        s["delta"] > 0 for group in splits.values() for s in group.values()
    )
    expenses = {}
    for field in ("tokens", "cost", "calls"):
        margins = []
        for k in sorted({r["case"] for r in rows}):
            margins.append(
                sum(
                    (1 if r["arm"] == "base" else -1) * r[field]
                    for r in rows
                    if r["case"] == k
                )
            )
        expenses[field] = {
            "saved": sum(x > 0 for x in margins),
            "extra": sum(x < 0 for x in margins),
            "p": sign_test(margins),
        }
    return {
        "overall": overall,
        "splits": splits,
        "criterion": passed,
        "exploratory_cost": expenses,
        "rows": rows,
    }


async def score(spec, folder=run.OUTPUT):
    pool = run.cases()
    sem = asyncio.Semaphore(4)

    async def evaluate(job):
        block, k, m, a = job
        cfg = spec["settings"][m][a]
        p = folder / run.path(job).name
        row = run.load(p)
        if not (
            row["job"] == job
            and row["model"] == cfg["model"]
            and row["peak"] <= 1
            and p.with_suffix(".started").exists()
        ):
            raise ValueError("invalid trial identity")
        case = run.make_case(*pool[k])
        if fingerprint(vars(case)) != spec["tasks"][k]:
            raise ValueError("different task")
        usage = row["usage"]
        within = (
            max(usage["calls"], len(row["admitted"])) <= spec["limit"]
            and usage["tokens"] <= cfg["max_total_tokens"]
            and usage["cost"] <= cfg["max_cost_usd"]
            and row["seconds"] <= cfg["max_wall_seconds"]
        )
        async with sem:
            public = bool((await run.grade(case, row["answer"]))["ok"])
            hidden = bool((await run.grade(case, row["answer"], True))["ok"])
        done = row["status"] == "done"
        return {
            "case": k,
            "arm": a,
            "model": cfg["model"],
            "block": block,
            "dataset": case.domain,
            "seconds": row["seconds"],
            "within": within,
            "direct": "direct-draft" in row["events"],
            "status": row["status"],
            "public": public,
            "hidden": hidden,
            "false_done": done and not hidden,
            "solved": bool(
                done
                and public
                and hidden
                and within
                and row["registered"]
                and not row["error"]
            ),
            "hash": fingerprint(row),
            **usage,
        }

    if not __debug__ or len(set(map(tuple, spec["jobs"]))) != len(spec["jobs"]):
        raise ValueError("invalid matrix")
    return analysis(await asyncio.gather(*(evaluate(job) for job in spec["jobs"])))


if __name__ == "__main__":
    print(json.dumps(asyncio.run(score(run.frozen())), indent=2))
