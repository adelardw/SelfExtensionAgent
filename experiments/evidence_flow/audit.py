"""Offline checks. Preserve failed trajectories and separate exposures from effects."""

import asyncio
import json
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from experiments.swarm_validation import audit as v
from experiments.swarm_validation import run as simulator

from . import panel
from .run import (
    ARMS,
    CASES,
    HERE,
    F,
    config,
    context,
    jobs,
    plan,
    projects,
    read,
    run,
    score,
)


def pairs(data, treatment, controls, names):
    return {arm: v.pair(data, treatment, arm, names) for arm in controls}


def verify_limits():
    for m in range(2):
        budgets = []
        for arm in ARMS:
            cfg = config(m, arm)
            v.demand(cfg.pop("swarm_evidence_flow") == (arm == "flow"), "policy")
            v.demand(cfg.pop("swarm_contract_scope") == (arm != "prior"), "scope")
            v.demand(
                cfg["orchestration"].pop("max_nodes") == (1 if arm == "single" else 7),
                "nodes",
            )
            budgets.append(F(cfg))
        v.demand(len(set(budgets)) == 1, "unequal configuration")


def original_inventory():
    return undo(run.core.source_hashes(), "evidence_flow/guard")


def reviewed_plan():
    spec = plan()
    spec["runtime"] = F(original_inventory())
    return spec


def coding():
    with (
        context(),
        patch.multiple(
            score,
            HERE=HERE,
            MODELS=projects.MODELS,
            CASES=CASES,
            manifest=reviewed_plan,
            jobs=jobs,
            config=config,
        ),
    ):
        verify_limits()
        rows = score.read_all()
        labels = read(HERE / "grades.json")
        events = [
            read(run.name_for(*job).with_suffix(".events.json")) for job in jobs()
        ]
        v.demand(
            F(rows) == labels["input"] and F(events) == labels["events"],
            "receipt drift",
        )
        for key in CASES:
            expected = {
                sha for r in rows if r["case"] == key for sha in r["candidates"]
            }
            checks = labels["checks"][key]
            v.demand(
                set(checks) == expected
                and all(type(x["ok"]) is bool for x in checks.values()),
                "grade coverage",
            )
        results = [score.measure(r, labels["checks"]) for r in rows]
    out = {}
    for model in [m[0] for m in projects.MODELS] + ["all"]:
        subset = [r for r in results if model in ("all", r["model"])]
        data = {
            ((r["model"], r["case"]), r["arm"]): {"ok": r["accepted"]} for r in subset
        }
        names = sorted({key for key, arm in data})
        totals = {}
        for arm in ARMS:
            sample = [r for r in subset if r["arm"] == arm]
            totals[arm] = {
                k: round(sum(x[k] for x in sample), 8)
                for k in (
                    "accepted",
                    "any_valid",
                    "valid_final",
                    "discarded_valid",
                    "false_public",
                    "incomplete",
                    "public",
                    "within",
                    "calls",
                    "tokens",
                    "usd",
                    "failed_requests",
                    "worker_calls",
                    "seconds",
                )
            }
            totals[arm].update(
                n=len(sample),
                delegated=sum(x["workers"] > 0 for x in sample),
                events=dict(
                    Counter(
                        e["kind"]
                        for r, tape in zip(results, events, strict=True)
                        if r["arm"] == arm and model in ("all", r["model"])
                        for e in tape
                    )
                ),
            )
        out[model] = {
            "arms": totals,
            "flow_vs": pairs(data, "flow", ARMS[:-1], names),
            "checks_vs_prior": v.pair(data, "checks", "prior", names),
            "accepted": {
                f"{m}/{k}": [a for a in ARMS if data[(m, k), a]["ok"]] for m, k in names
            },
        }
    return {"by_model": out, "measurements": results, "label_digest": F(labels)}


def verify_result(r, task, m, key, arm, sha):
    v.demand(
        (r["model"], r["task"], r["arm"], r["plan"]) == (m, key, arm, sha), "wrong cell"
    )
    v.verify_calls(r, m)
    v.demand(
        0 <= r["seconds"] <= simulator.LIMITS["seconds"] or r["failure"] == "timeout",
        "wall time",
    )
    v.demand(
        r["ok"] is (not r["failure"] and simulator.replay(task, r["answer"])),
        "replay mismatch",
    )
    for c in r["calls"]:
        if c.get("graded"):
            v.demand(
                (not simulator.check(task, c["starts"]))
                == simulator.replay(task, c["starts"]),
                "simulator mismatch",
            )


async def schedules():
    with panel.protocol():
        inventory = original_inventory()
        actual = simulator.digest

        def historical_digest(p):
            if str(p) == "src/harness/failure_feedback.py":
                snapshot = actual(HERE / "../release_replay/limit/feedback.snapshot")
                v.demand(snapshot == inventory[str(p)], "feedback drift")
                return snapshot
            if str(p) == "src/harness/recursive.py":
                snapshot = actual(HERE / "guard/recursive.snapshot")
                v.demand(snapshot == inventory[str(p)], "controller drift")
                return snapshot
            return actual(p)

        with patch.object(simulator, "digest", historical_digest):
            sha = simulator.freeze(panel.PANEL)
        costs = []
        totals = {}
        traces = {}
        for model in simulator.MODELS:
            data = {}
            activity = {arm: Counter() for arm in panel.ARMS}
            for key in panel.SPECS:
                task, _ = simulator.build(key)
                root = read(panel.PANEL / f"{model}-{key}-prefix.json")
                verify_result(root, task, model, key, "prefix", sha)
                costs.extend(root["calls"])
                for arm in panel.ARMS:
                    r = read(panel.PANEL / f"{model}-{key}-{arm}.json")
                    verify_result(r, task, model, key, arm, sha)
                    data[key, arm] = r
                    independent = arm in {"langchain", "deepagents"}
                    if not independent:
                        v.demand(
                            r["calls"][:1] == root["calls"], "unequal first sample"
                        )
                    costs.extend(r["calls"][0 if independent else 1 :])
                    stats = activity[arm]
                    stats.update(
                        ok=int(r["ok"]),
                        n=1,
                        failed=int(bool(r["failure"])),
                        calls=len(r["calls"]),
                        tokens=sum(c["tokens"] for c in r["calls"]),
                        usd=sum(c["usd"] for c in r["calls"]),
                    )
                    if r["failure"]:
                        continue
                    edges = await v.verify_graph(task, r)
                    if arm == "no_peer":
                        v.demand(not edges.get("peer_evidence"), "forbidden edge")
                    stats.update({k: n for k, n in edges.items() if k != "depth"})
                    stats["max_depth"] = max(stats["max_depth"], edges.get("depth", 0))
                    stats.update(
                        e["kind"]
                        for e in r["events"]
                        if e["kind"] in {"route", "offer", "narrow"}
                    )
                    if edges.get("cross_branch"):
                        traces[f"{model}-{key}-{arm}"] = {**edges, "ok": r["ok"]}
            totals[model] = {
                "arms": {
                    a: {**s, "usd": round(s["usd"], 8)} for a, s in activity.items()
                },
                "flow_vs": pairs(
                    data, "flow", [a for a in panel.ARMS if a != "flow"], panel.SPECS
                ),
                "solved": {
                    key: [a for a in panel.ARMS if data[key, a]["ok"]]
                    for key in panel.SPECS
                },
            }
        return {
            "actual_calls": len(costs),
            "actual_tokens": sum(c["tokens"] for c in costs),
            "actual_usd": round(sum(c["usd"] for c in costs), 8),
            "by_model": totals,
            "exchanges": traces,
            "receipt_digest": F([read(p) for p in sorted(panel.PANEL.glob("*.json"))]),
        }


def evaluate():
    return {
        "coding": coding(),
        "schedules": asyncio.run(schedules()),
        "regression": read(HERE / "regression.json")["counts"],
    }


if __name__ == "__main__":
    result = evaluate()
    target = HERE / "summary.json"
    if target.exists():
        v.demand(result == read(target), "summary drift")
    else:
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for name in ("coding", "schedules"):
        for model, details in result[name]["by_model"].items():
            print(
                model,
                {
                    a: (
                        x.get("accepted", x.get("ok")),
                        x["tokens"],
                        x.get("cross_branch", 0),
                        x.get("peer_between_groups", 0),
                    )
                    for a, x in details["arms"].items()
                },
            )
