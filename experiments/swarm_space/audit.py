"""Audit the immutable records. --grade additionally runs isolated checkers, never inference."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESIGN = "3bd78662af5bffaa703f9283e7be1fe8fa697df2a57b333b6e32eef356cfbe40"
COMMIT = "3adce6cd30889fafe91caaaf67cf1595c836fbdbc56c79e9766103b8d470a37b"
SCORES = "f934efcfc179b7913e74445fb9dcf84d43b554add892e1b50ba33856b295a2b7"
ARMS = ("solo", "feedback", "space")


def check(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {where}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inspect(row, spec, job):
    _, case, arm = job
    cfg = spec["config"][arm]
    u = row["usage"]
    problem = spec["projects"][case]
    trace = row["trace"]
    start = trace[-1]
    check(
        job == [row["rep"], row["case"], row["arm"]]
        and row["domain"] == problem["domain"],
        job,
    )
    check(row["sha"] == hashlib.sha256(row["source"].encode()).hexdigest(), job)
    check(start["kind"] == "replay" and start["sha"] == problem["draft"], job)
    check(
        u["model"] == cfg["model"] == "qwen/qwen3.5-9b"
        and set(u["endpoints_used"]) <= {"PrimeIntellect"}
        and cfg["orchestration"]["cloud_slots"] == 1
        and cfg["orchestration"]["same_model"]
        and not cfg["orchestration"]["decision"]["max_calls"]
        and not cfg["orchestration"]["critic"]["enabled"]
        and not cfg["learn"]
        and not cfg["allow_web"],
        job,
    )
    # TrialModel increments admissions *before* OpenRouterModel checks the budget.
    # No transport retries. Require exact reconciliation of all excess entries.
    blocked = sum(
        name == "BudgetExceeded" and status is None
        for _, name, status in row["problems"]
    )
    check(
        row["admitted"] == u["calls"] + blocked
        and blocked + u["truncated_outputs"] == len(row["problems"])
        and all(
            name in {"BudgetExceeded", "OutputBudgetExceeded"} and status is None
            for _, name, status in row["problems"]
        )
        and not u["failed_requests"],
        job,
    )
    check(
        0 < u["calls"]
        <= cfg["orchestration"]["allocation"]["max_model_calls"]
        == 10
        and u["tokens_in"] + u["tokens_out"]
        == u["tokens"]
        <= cfg["max_total_tokens"]
        == 42000
        and u["cost"] <= cfg["max_cost_usd"] == 0.006
        and row["seconds"] <= cfg["max_wall_seconds"] == 420,
        job,
    )
    previews = [e for e in trace if e["kind"] == "preview"]
    workers = [e for e in trace if e["kind"] == "branch"]
    if arm == "solo":
        check(not workers and not previews, job)
    else:
        check(
            previews
            and previews[0]["actor"] == "main"
            and previews[0]["digest"] == start["sha"]
            and not previews[0]["ok"],
            job,
        )
        for e in trace:
            if e["kind"] == "dispatch" and e["action"] == "delegate":
                check(e["workers"] == e["capacity"] == 1 and min(e["net"]) > 0, job)
        for worker in workers:
            packets = [
                e
                for e in trace
                if e["kind"] == "delivery" and e["actor"] == worker["actor"]
            ]
            check(
                len(packets) == 1
                and packets[0]["payload_bytes"] == worker["context_bytes"]
                and packets[0]["mode"] == worker["mode"],
                job,
            )
            if worker["mode"] in ("reason", "implement"):
                check(
                    not set(packets[0]["fields"]).intersection(
                        {"draft", "failure", "untrusted_examples"}
                    ),
                    job,
                )
            if arm == "space":
                check(
                    sum(
                        e["kind"] == "variant" and e["actor"] == worker["actor"]
                        for e in trace
                    )
                    == 1,
                    job,
                )
    check(start["checks"] >= len(previews), job)
    match = [e["actor"] for e in previews if e["digest"] == row["sha"] and e["ok"]]
    return {
        "case": case,
        "domain": row["domain"],
        "arm": arm,
        "public": row["public"],
        "stop": row["stop"],
        "attempts": row["admitted"],
        "blocked": blocked,
        "workers": len(workers),
        "nested": sum(w["parent"] != "main" for w in workers),
        "checks": start["checks"],
        "previews": len(previews),
        "match": match,
        **{
            k: u[k]
            for k in (
                "calls",
                "tokens",
                "cost",
                "truncated_outputs",
                "failed_requests",
                "cost_estimated",
            )
        },
    }


def load():
    m = ROOT / "manifest.json"
    check(sha(m) == DESIGN, "design")
    spec = read(m)
    for k, h in spec["files"].items():
        check(sha(ROOT.parent / k) == h, k)
    expected = {(0, k, a) for k in spec["projects"] for a in ARMS}
    check(
        expected == set(map(tuple, spec["plan"]))
        and len(expected) == len(spec["plan"]) == 27,
        "coverage",
    )
    paths = [
        ROOT / "runs" / f"{rep}-{case}-{arm}.json" for rep, case, arm in spec["plan"]
    ]
    check(
        set(paths) == set((ROOT / "runs").glob("*.json")),
        "incomplete or additional trials",
    )
    records = []
    for p, job in zip(paths, spec["plan"], strict=True):
        row = read(p)
        records.append((row, inspect(row, spec, job), job))
    return spec, {p.name: sha(p) for p in paths}, records


async def grade():
    from .run import design, fixtures, lock
    from .run import grade as judge

    with fixtures():
        spec, hashes, records = load()
        check(spec == design(), "runtime or project changed")
        lock(ROOT / "committed.json", hashes)
        scores = []
        for r, _, job in records:
            verdict = await judge(r["case"], r["source"], False)
            check(type(verdict["ok"]) is bool, job)
            scores.append(
                {
                    "job": job,
                    "sha": r["sha"],
                    "accepted": verdict["ok"],
                    "passed": verdict["ok"] and r["public"] and r["status"] == "done",
                    "metrics": verdict.get("metrics"),
                    "axioms": verdict.get("axioms"),
                }
            )
        lock(ROOT / "scores.json", scores)


def report():
    _, hashes, records = load()
    check(sha(ROOT / "committed.json") == COMMIT, "sealed submissions")
    check(sha(ROOT / "scores.json") == SCORES, "archived grades")
    check(read(ROOT / "committed.json") == hashes, "commit")
    rows = []
    for (r, stats, job), score in zip(records, read(ROOT / "scores.json"), strict=True):
        check(
            score["job"] == job
            and score["sha"] == r["sha"]
            and type(score["accepted"]) is bool,
            job,
        )
        passed = score["accepted"] and r["status"] == "done" and r["public"]
        check(score["passed"] == passed, job)
        if passed and r["domain"] == "ml":
            m = score["metrics"]
            check(
                len(m) == 5
                and (
                    max(m) <= 60
                    if r["case"] == "height"
                    else min(m) >= {"coast": 0.87, "digits": 0.91}[r["case"]]
                ),
                job,
            )
        if passed and r["domain"] == "math":
            check(
                set(score["axioms"]) <= {"Classical.choice", "Quot.sound", "propext"},
                job,
            )
        rows.append(dict(stats, accepted=score["accepted"], passed=passed))
    totals = {}
    for arm in ARMS:
        sample = [r for r in rows if r["arm"] == arm]
        counter = Counter()
        for r in sample:
            counter.update({k: v for k, v in r.items() if isinstance(v, (int, float))})
            counter[r["domain"]] += int(r["passed"])
        counter["cost"] = round(counter["cost"], 8)
        totals[arm] = dict(counter)
    paired = {}
    for a in ("solo", "feedback"):
        wins = {r["case"] for r in rows if r["arm"] == a and r["passed"]}
        space = {r["case"] for r in rows if r["arm"] == "space" and r["passed"]}
        paired[a] = {
            "space_only": sorted(space - wins),
            "baseline_only": sorted(wins - space),
            "both": sorted(space & wins),
            "neither": 9 - len(space | wins),
        }
    return {
        "design": DESIGN,
        "commit_sha": sha(ROOT / "committed.json"),
        "scores_sha": sha(ROOT / "scores.json"),
        "summary": totals,
        "paired": paired,
        "runs": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.grade:
        asyncio.run(grade())
    data = report()
    p = ROOT / "report.json"
    if p.exists():
        check(read(p) == data, "report")
    elif args.grade:
        with p.open("x") as out:
            out.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "runs"}, indent=2))
