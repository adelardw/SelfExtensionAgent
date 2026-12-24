"""Re-evaluate complete blocks. Never invoke inference, substitute a draft or drop a failure."""

import asyncio
import json
from collections import Counter
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from .checks import copy_deps, grade
from .run import ARMS, CASES, MODELS, ROOT, core, jobs, manifest, path_for, settings


def sign_test(differences):
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def compare(rows, other):
    by_key = {(r["case"], r["model"], r["arm"]): int(r["ok"]) for r in rows}
    assert len(by_key) == len(rows) == len(CASES) * len(MODELS) * len(ARMS)
    delta = {
        (c, m): by_key[c, m, "recursive"] - by_key[c, m, other]
        for c in CASES
        for m in MODELS
    }
    tasks = {c: sum(delta[c, m] for m in MODELS) for c in CASES}
    domains = {
        d: sum(v for c, v in tasks.items() if CASES[c].domain == d)
        for d in ("swe", "ml", "lean")
    }
    models = {m: sum(delta[c, m] for c in CASES) for m in MODELS}
    p = sign_test(tasks.values())
    return {
        "wins": sum(x > 0 for x in delta.values()),
        "losses": sum(x < 0 for x in delta.values()),
        "ties": sum(x == 0 for x in delta.values()),
        "task_delta": tasks,
        "domain_delta": domains,
        "model_delta": models,
        "task_sign_p": p,
        "met": p <= 0.025 and min(domains.values()) > 0 and min(models.values()) > 0,
    }


def within(r):
    u = r["usage"]
    cfg = settings(r["arm"], u["model"])
    return (
        0 <= u["tokens"] <= cfg["max_total_tokens"]
        and 0 <= u["cost"] <= cfg["max_cost_usd"]
        and 0 <= r["seconds"] <= cfg["max_wall_seconds"]
        and u["calls"] + u["failed_requests"]
        <= len(r["actors"])
        <= cfg["orchestration"]["allocation"]["max_model_calls"]
    )


def report(rows):
    results = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        results[arm] = {
            key: round(sum(r[key] for r in group), 8)
            for key in (
                "ok",
                "artifact",
                "public",
                "calls",
                "seconds",
                "cost",
                "tokens",
                "previews",
                "workers",
                "truncated",
                "over_budget",
            )
        }
        for attr in ("domain", "model"):
            results[arm][attr] = {
                key: sum(r["ok"] for r in group if r[attr] == key)
                for key in sorted({r[attr] for r in group})
            }
        for attr in ("events", "efforts", "modes"):
            freq = Counter()
            for r in group:
                freq.update(r[attr])
            results[arm][attr] = dict(freq)
        results[arm]["stop"] = dict(Counter(r["stop"] for r in group))
        results[arm]["with_workers"] = sum(r["workers"] > 0 for r in group)
    paired = {a: compare(rows, a) for a in ("solo", "flat")}
    return {
        "totals": results,
        "paired": paired,
        "met": all(r["met"] for r in paired.values()),
        "rows": rows,
    }


async def main():
    frozen = json.loads((ROOT / "manifest.json").read_text())
    current = manifest()
    if frozen["sources"] != current["sources"]:
        from .history import field_hashes

        current["sources"] = core.fingerprint(field_hashes(core.source_hashes()))
    if json.loads(json.dumps(current)) != frozen:
        raise RuntimeError("protocol changed")
    paths = [(job, path_for(*job)) for i in range(len(CASES)) for job in jobs(i)]
    if not all(p.is_file() for _, p in paths):
        raise RuntimeError("wait for all runs")
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for (case, model, arm), p in paths:
            r = json.loads(p.read_bytes())
            u = r["usage"]
            c = CASES[case]
            assert (case, model, arm, c.domain) == (
                r["case"],
                u["model"],
                r["arm"],
                r["domain"],
            )
            assert arm != "solo" or set(r["actors"]) <= {"main"}
            check = await grade(c, r["answer"], True, runtime)
            ok = bool(
                check["ok"] and r["public"] and r["status"] == "done" and within(r)
            )
            events = r["events"]
            row = {
                "case": case,
                "arm": arm,
                "model": model,
                "domain": c.domain,
                "ok": ok,
                "artifact": bool(check["ok"]),
                "public": r["public"],
                "stop": r["stop"],
                "over_budget": not within(r),
                "calls": u["calls"],
                "tokens": u["tokens"],
                "cost": u["cost"],
                "seconds": r["seconds"],
                "previews": r["activity"].get("preview", 0),
                "truncated": u["truncated_outputs"],
                "workers": len(set(r["actors"]) - {"main"}),
                "events": dict(Counter(e["kind"] for e in events)),
                "efforts": dict(
                    Counter(e["effort"] for e in events if e["kind"] == "branch")
                ),
                "modes": dict(
                    Counter(e["mode"] for e in events if e["kind"] == "branch")
                ),
                "hash": core.fingerprint(r),
            }
            rows.append(row)
            print(p.stem, ok, check["ok"], flush=True)
    stats = report(rows)
    core.freeze(ROOT / "scores.json", stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
