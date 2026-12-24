"""Paired, task-level analysis of the frozen live trial. No LLM access."""

import json
from collections import Counter
from math import comb
from statistics import median

from experiments.project_compare.projects import digest
from experiments.tool_transfer.run import save
from src.coding.swarm_policy import MODEL

from .run import ARMS, ROOT, cell, plan


def sign_tail(wins, losses):
    n = wins + losses
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2**n


def holm(tests):
    ordered = sorted(tests, key=tests.get)
    running = 0.0
    adjusted = {}
    for i, key in enumerate(ordered):
        running = max(running, (len(tests) - i) * tests[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def paired(rows):
    tasks = sorted({r["case"] for r in rows})
    counts = Counter((r["case"], r["arm"]) for r in rows if r["passed"])
    out = {}
    for arm in ARMS[:-1]:
        gaps = {t: counts[t, "evolved"] - counts[t, arm] for t in tasks}
        w = sum(d > 0 for d in gaps.values())
        lost = sum(d < 0 for d in gaps.values())
        out[arm] = {
            "wins": w,
            "losses": lost,
            "ties": len(tasks) - w - lost,
            "differences": gaps,
            "p": sign_tail(w, lost),
        }
    for k, adj in holm({a: s["p"] for a, s in out.items()}).items():
        out[k]["holm"] = adj
    return out


def breakdown(rows, key):
    return {
        str(val): {
            a: sum(r[key] == val and r["arm"] == a and r["passed"] for r in rows)
            for a in ARMS
        }
        for val in sorted({r[key] for r in rows})
    }


def summarize(rows):
    by_domain, by_rep = (breakdown(rows, k) for k in ("domain", "rep"))
    tests = paired(rows)
    return {
        "arms": {a: totals([r for r in rows if r["arm"] == a]) for a in ARMS},
        "tasks": breakdown(rows, "case"),
        "domains": by_domain,
        "repetitions": by_rep,
        "paired": tests,
        "strict_consistency": bool(rows)
        and all(
            group["evolved"] > max(group[a] for a in ARMS[:-1])
            for group in [*by_domain.values(), *by_rep.values()]
        ),
        "all_holm_below_005": all(t["holm"] < 0.05 for t in tests.values()),
    }


def totals(rows):
    stats = Counter()
    for r in rows:
        u = r["usage"]
        for k in (
            "tokens",
            "tokens_in",
            "tokens_out",
            "cached_tokens",
            "calls",
            "failed_requests",
            "truncated_outputs",
            "cost_estimated",
            "cost",
        ):
            stats[k] += u[k]
        stats["admitted"] += r["admitted"]
        stats["strict"] += r["passed"]
        stats["artifact"] += r["accepted"]
        stats["public"] += r["public"]
        stats["public_but_rejected"] += r["public"] and not r["accepted"]
        events = r["trace"]
        workers = [e for e in events if e["kind"] == "branch"]
        stats["workers"] += len(workers)
        stats["worker_context_bytes"] += sum(e["context_bytes"] for e in workers)
        stats["delegated_runs"] += bool(workers)
        stats["solved_with_delegation"] += bool(workers) and r["passed"]
        stats["policy_runs"] += any(e["kind"] == "policy" for e in events)
        stats["policy_steps"] += sum(e["kind"] == "policy-step" for e in events)
        stats["first_draft_passed"] += any(
            e["kind"] == "allocation" and e["initial_pass"] for e in events
        )
    return {
        **stats,
        "n": len(rows),
        "cost": round(stats["cost"], 9),
        "median_seconds": median(r["seconds"] for r in rows) if rows else None,
    }


def checked_rows():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    scores = json.loads((ROOT / "scores.json").read_bytes())
    if (
        manifest["plan"] != [list(j) for j in plan()]
        or [s["job"] for s in scores] != manifest["plan"]
    ):
        raise ValueError("Incomplete or reordered evaluation")
    for score in scores:
        job = score["job"]
        r = json.loads(cell(*job).read_bytes())
        cfg, u = manifest["config"][r["arm"]], r["usage"]
        expected = score["accepted"] and r["public"] and r["status"] == "done"
        if (
            job != [r["rep"], r["case"], r["arm"]]
            or r["domain"] != manifest["projects"][r["case"]]["domain"]
            or r["sha"] != digest(r["source"].encode())
            or expected != score["passed"]
            or u["model"] != MODEL
            or cfg["model"] != MODEL
            or set(u["endpoints_used"]) - {"PrimeIntellect"}
            or max(r["admitted"], u["calls"])
            > cfg["orchestration"]["allocation"]["max_model_calls"]
            or u["tokens"] > cfg["max_total_tokens"]
            or u["cost"] > cfg["max_cost_usd"]
            or r["seconds"] > cfg["max_wall_seconds"]
        ):
            raise ValueError(f"Trial identity, score or budget mismatch {job}")
        yield {**r, **score}


def analyze():
    rows = list(checked_rows())
    issues = [
        r
        for r in rows
        if r["problems"] or r["usage"]["failed_requests"] or r["status"] == "exception"
    ]
    blocked = {(r["case"], r["rep"]) for r in issues}
    clean = [r for r in rows if (r["case"], r["rep"]) not in blocked]
    return {
        "model": MODEL,
        "endpoints": sorted({e for r in rows for e in r["usage"]["endpoints_used"]}),
        "reported_usd": round(sum(r["usage"]["cost"] for r in rows), 9),
        "primary": summarize(rows),
        "issues": [
            {"job": r["job"], "problems": r["problems"], "stop": r["stop"]}
            for r in issues
        ],
        "complete_blocks_without_errors": summarize(clean),
        "sha256": {
            p.name: digest(p.read_bytes())
            for p in [
                ROOT / "manifest.json",
                ROOT / "scores.json",
                *(cell(*j) for j in plan()),
            ]
        },
    }


def main():
    report = analyze()
    out = ROOT / "summary.json"
    if out.exists():
        if report != json.loads(out.read_bytes()):
            raise ValueError("Evaluation changed")
    else:
        save(out, report)
    print(json.dumps(report["primary"], indent=2))
    print(report["reported_usd"], "USD")


if __name__ == "__main__":
    main()
