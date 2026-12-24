"""Audit receipts, paired configurations and outcomes without asking a model."""

import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from src.runtime import hitl

from . import repeat, transfer
from .run import CASES, HERE, base, manifest


def read(path):
    return json.loads(path.read_bytes())


def demand(condition, where):
    if not condition:
        raise ValueError(f"Evidence mismatch at {where}")


async def outcome(case, answer):
    result = await base.grade(case, answer)
    demand(result["exit_code"] >= 0, "grader unavailable")
    return result["ok"]


async def cohort(name, cases, spec, version, recheck):
    root = HERE / name
    with patch.object(base, "CASES", cases):
        expected = json.loads(json.dumps({**spec(), "version": version}))
        jobs = list(base.jobs())
    demand(read(root / "manifest.json") == expected, name)
    scores = read(root / "scores.json")
    demand(len(scores) == len(jobs), name)
    totals = {a: Counter() for a in base.ARMS}
    rows = []
    for score, job, cfg in zip(scores, jobs, expected["configs"], strict=True):
        task, model, arm = job
        path = root / ("-".join(map(str, job)) + ".json")
        d = read(path)
        case = cases[task]
        common = base.config(case, base.MODELS[model], "prior")
        demand({**common, "swarm_control": arm == "control"} == cfg, job)
        demand(
            d["job"] == score["job"] == list(job)
            and path.with_suffix(".started").exists(),
            job,
        )
        demand(score["receipt"] == base.fingerprint(d), job)
        u = d["usage"]
        demand(u["model"] == cfg["model"], job)
        within = (
            0 <= u["tokens"] <= cfg["max_total_tokens"]
            and 0 <= u["cost"] <= cfg["max_cost_usd"]
            and d["admitted"] + d["owner"] <= cfg["max_turns"]
            and 0 <= d["seconds"] <= cfg["max_wall_seconds"]
        )
        done = d["status"] == "done"
        hidden = score["hidden"]
        if recheck:
            demand(await outcome(case, d["answer"]) == hidden, job)
        ok = bool(done and hidden and within and not d["error"])
        demand(within == score["within"] and ok == score["ok"], job)
        t = totals[arm]
        t.update(
            runs=1,
            solved=int(ok),
            within=int(within),
            done=int(done),
            false_done=int(done and not hidden),
            tokens=u["tokens"],
            usd=u["cost"],
            calls=u["calls"],
            admitted=d["admitted"],
            provider_issues=len(d["issues"]),
            estimated=int(bool(u["cost_estimated"])),
        )
        for event in d["events"]:
            k = event["kind"]
            if k == "graph-dispatch":
                t[event["action"]] += 1
            if k == "contrast-result":
                t["comparable_pairs"] += 1
                t["both_unique"] += int(all(event["unique"]))
            if k == "competence":
                t["wire_priced"] += int(event.get("source") == "draft")
            if k == "exchange-input":
                t[event["edge"]] += 1
            if k == "operator-search":
                t["tested_edits"] += event["tested"]
            if (
                k == "recovery-local"
                and event["method"] == "operator"
                and event["passed"]
            ):
                t["local_pass"] += 1
            if k in {"recovery-unmeasured", "recovery-reprobe"}:
                t[k] += 1
        rows.append(
            {
                "job": job,
                "done": done,
                "ok": ok,
                "usd": u["cost"],
                "tokens": u["tokens"],
            }
        )
    for total in totals.values():
        total["usd"] = round(total["usd"], 10)
    return {"totals": totals, "rows": rows}


async def main(recheck):
    if recheck:
        hitl.set_work_mode("auto")
    hashes = undo(base.source_hashes(), "chain")
    current = base.fingerprint(hashes)
    first = base.fingerprint(undo(hashes, "control/second"))
    demand(first == read(HERE / "versions.json")["after"], "first runtime")
    demand(current == read(HERE / "second/versions.json")["after"], "current runtime")
    out = {}
    for name, cases, spec, version in (
        ("trial", CASES, manifest, first),
        ("repeat", CASES, repeat.spec, current),
        ("transfer", transfer.CASES, transfer.spec, current),
    ):
        out[name] = await cohort(name, cases, spec, version, recheck)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main("--recheck" in sys.argv))
