"""Blind offline scoring of all unique public candidates after trials end."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.field_trial.checks import grade

from .run import CASES, HERE, MODELS, F, config, core, jobs, manifest, name_for


def read_all():
    original = json.loads((HERE / "manifest.json").read_text())
    if original != json.loads(json.dumps(manifest())):
        raise ValueError("unregistered version")
    rows = []
    initial = {}
    for job in jobs():
        row = json.loads(name_for(*job).read_text())
        case, m, _arm = job
        if [row["case"], row["model_index"], row["arm"]] != job or row["usage"][
            "model"
        ] != MODELS[m][0]:
            raise ValueError("wrong identity")
        if initial.setdefault(case, row["initial"]) != row["initial"]:
            raise ValueError("mismatched initial directory")
        if any(F(source) != key for key, source in row["candidates"].items()):
            raise ValueError("candidate digest")
        if any(p["candidate"] not in row["candidates"] for p in row["previews"]):
            raise ValueError("lost preview")
        if row["final"] is not None and row["final"] not in row["candidates"]:
            raise ValueError("lost output")
        rows.append(row)
    return rows


def within(r):
    cfg = config(r["model_index"], r["arm"])
    u = r["usage"]
    b = r["budget"]
    return bool(
        b
        and u["calls"] <= 9
        and len(r["packets"]) <= 9
        and r["peak"] <= 1
        and u["tokens"] <= cfg["max_total_tokens"]
        and b["accounted"] <= cfg["max_total_tokens"]
        and not b["reserved"]
        and u["cost"] <= cfg["max_cost_usd"]
        and r["seconds"] <= cfg["max_wall_seconds"]
    )


def measure(r, checks):
    scores = {key: checks[r["case"]][key]["ok"] for key in r["candidates"]}
    final = scores.get(r["final"], False)
    u = r["usage"]
    admitted = within(r)
    passed = bool(final and admitted and r["status"] == "done" and r["public"])
    origins = {p["actor"] for p in r["previews"] if scores[p["candidate"]]}
    return {
        "arm": r["arm"],
        "case": r["case"],
        "model": u["model"],
        "domain": r["domain"],
        "accepted": passed,
        "any_valid": any(scores.values()),
        "valid_final": bool(final),
        "valid_preview_actors": sorted(origins),
        "discarded_valid": not final and any(scores.values()),
        "false_public": r["public"] and not final and final is not None,
        "incomplete": final is True and not passed,
        "unknown": None in scores.values(),
        "public": r["public"],
        "within": admitted,
        "calls": u["calls"],
        "usd": u["cost"],
        "tokens": u["tokens"],
        "seconds": r["seconds"],
        "failed_requests": u["failed_requests"],
        "workers": len(set(r["actors"]) - {"main"}),
        "worker_calls": sum(x != "main" for x in r["actors"]),
        "candidates": len(scores),
        "status": r["status"],
        "stop": r["stop"],
    }


def aggregate(rows):
    results = {}
    for arm in ("single", "swarm"):
        subset = [r for r in rows if r["arm"] == arm]
        stats = {
            k: round(sum(r[k] for r in subset), 8)
            for k in (
                "accepted",
                "any_valid",
                "valid_final",
                "discarded_valid",
                "false_public",
                "incomplete",
                "unknown",
                "public",
                "within",
                "calls",
                "usd",
                "tokens",
                "seconds",
                "failed_requests",
                "worker_calls",
                "candidates",
            )
        }
        stats.update(
            n=len(subset),
            with_workers=sum(r["workers"] > 0 for r in subset),
            stops=dict(Counter(r["stop"] for r in subset)),
        )
        results[arm] = stats
    indexed = {(r["case"], r["model"], r["arm"]): r["accepted"] for r in rows}
    pairs = [
        (ok, indexed[c, m, "swarm"])
        for (c, m, a), ok in indexed.items()
        if a == "single"
    ]
    assert len(pairs) * 2 == len(indexed) == len(rows)
    results["pairs"] = {
        "n": len(pairs),
        "swarm_only": sum(y and not x for x, y in pairs),
        "single_only": sum(x and not y for x, y in pairs),
        "both": sum(x and y for x, y in pairs),
        "neither": sum(not x and not y for x, y in pairs),
    }
    return results


async def main():
    raw = read_all()
    checks = {}
    for r in raw:
        case = r["case"]
        grades = checks.setdefault(case, {})
        for key, code in r["candidates"].items():
            if key in grades:
                continue
            with TemporaryDirectory() as d:
                try:
                    score = await grade(CASES[case], code, True, Path(d).resolve())
                    grades[key] = {
                        "ok": score["ok"],
                        "diagnostic": score["output"][-440:],
                        "axioms": score.get("axioms"),
                    }
                except (RuntimeError, TimeoutError) as exc:
                    grades[key] = {"ok": None, "diagnostic": type(exc).__name__}
    core.guard_text(json.dumps(checks))
    rows = [measure(r, checks) for r in raw]
    result = {
        "checks": checks,
        "rows": rows,
        "all": aggregate(rows),
        "input": F(raw),
        "by_model": {
            m: aggregate([r for r in rows if r["model"] == m]) for m, _ in MODELS
        },
        "by_domain": {
            d: aggregate([r for r in rows if r["domain"] == d])
            for d in ("swe", "ml", "lean")
        },
    }
    print(json.dumps(result["all"], indent=2))
    if any(r["unknown"] for r in rows):
        raise RuntimeError("ungraded candidate")
    path = HERE / "score.json"
    if path.exists():
        previous = json.loads(path.read_text())
        assert previous["input"] == result["input"] and previous["rows"] == rows
        assert {
            k: {i: v["ok"] for i, v in b.items()} for k, b in previous["checks"].items()
        } == {k: {i: v["ok"] for i, v in b.items()} for k, b in checks.items()}
    else:
        core.freeze(path, result)


if __name__ == "__main__":
    asyncio.run(main())
