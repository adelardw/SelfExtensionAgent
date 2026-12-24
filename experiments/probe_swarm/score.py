"""Audit charges, independently grade selections and separate local search from delegation."""

import asyncio
from collections import Counter

from .run import (
    ARMS,
    CASES,
    CHECKS,
    LIMIT,
    MODELS,
    ROOT,
    design,
    engine,
    fingerprint,
    grade,
    read,
)


def totals(rows):
    return {
        arm: {
            k: round(sum(r[k] for r in rows if r["arm"] == arm), 10)
            for k in ("ok", "public", "tokens", "cost", "checks", "slots")
        }
        for arm in ARMS
    }


async def score():
    tasks = design()
    selections = {
        (m, c): read(ROOT / m / (c + ".selection.json")) for m in MODELS for c in CASES
    }
    table = []
    usage = Counter()
    for model, cfg in MODELS.items():
        folder = ROOT / model
        files = {f.stem: read(f) for f in folder.glob("?" * 64 + ".json")}
        used = set()
        assert len(files) <= 126
        for key in sorted(files):
            receipt = files[key]
            u = receipt["usage"]
            assert u["model"] == cfg["model"]
            assert (
                u["cost"] <= cfg["max_cost_usd"]
                and u["tokens"] <= cfg["max_total_tokens"]
            )
            assert u["calls"] + u["failed_requests"] == 1
            usage.update(
                {
                    k: u[k]
                    for k in (
                        "tokens",
                        "cost",
                        "calls",
                        "failed_requests",
                        "cost_estimated",
                    )
                }
            )
            if receipt["error"]:
                usage[receipt["error"]] += 1
        for case in CASES:
            record = selections[model, case]
            assert set(record["arms"]) == set(ARMS)
            assert len({a["used"][0] for a in record["arms"].values()}) == 1
            assert all(fingerprint(t) == k for k, t in record["artifacts"].items())
            grades = {}
            for arm in ARMS:
                a = record["arms"][arm]
                used.update(a["used"])
                assert 1 <= len(a["used"]) <= LIMIT and len(a["checks"]) <= CHECKS
                for field in ("tokens", "cost"):
                    assert a[field] == round(
                        sum(files[k]["usage"][field] for k in a["used"]), 10
                    )
                pick = a["pick"]
                if pick:
                    assert (
                        pick in a["checks"]
                        and record["public"][pick]
                        and pick in a["approved"]
                    )
                    if pick in a["probes"]:
                        assert (
                            record["reports"][pick]
                            and not record["reports"][pick]["failed"]
                        )
                    if pick not in grades:
                        grades[pick] = await grade(
                            case, record["artifacts"][pick], False
                        )
                else:
                    assert not a["approved"]
                result = grades.get(pick, {})
                events = a["events"]
                groups = [e for e in events if e["kind"] in ("group", "wave")]
                if arm.startswith("swarm"):
                    assert sum(len(g["roles"]) for g in groups) == len(a["used"]) - 1
                local = any(e["kind"] == "local" and e["ok"] for e in events)
                composed = any(
                    e["kind"] == "assemble"
                    and len(e["actors"]) > 1
                    and e["digest"] == pick
                    for e in events
                )
                table.append(
                    {
                        "model": model,
                        "case": case,
                        "domain": tasks[case]["domain"],
                        "arm": arm,
                        "pick": pick,
                        "ok": bool(result.get("ok")),
                        "public": bool(pick),
                        "metrics": result.get("metrics"),
                        "axioms": result.get("axioms"),
                        "slots": len(a["used"]),
                        "checks": len(a["checks"]),
                        "probes": len(a["probes"]),
                        "refuted": sum(
                            bool(
                                record["reports"][k] and record["reports"][k]["failed"]
                            )
                            for k in a["probes"]
                        ),
                        "blocked": sum(
                            bool(
                                record["public"][k]
                                and record["reports"][k]
                                and record["reports"][k]["failed"]
                            )
                            for k in a["probes"]
                        ),
                        "cost": a["cost"],
                        "tokens": a["tokens"],
                        "local": local,
                        "joined": composed,
                        "depth": max(
                            [0] + [g.get("level", g.get("depth")) for g in groups]
                        ),
                        "waves": [len(g["roles"]) for g in groups],
                    }
                )
            print(model, case, [x["ok"] for x in table[-4:]], flush=True)
        assert used == set(files)
    pairs = {}
    for arm in ARMS[:-1]:
        deltas = Counter()
        for m, c in selections:
            d = {r["arm"]: r["ok"] for r in table if r["model"] == m and r["case"] == c}
            deltas[str(int(d["swarm_checked"]) - int(d[arm]))] += 1
        pairs[arm] = dict(deltas)
    usage["cost"] = round(usage["cost"], 10)
    report = {
        "rows": table,
        "totals": totals(table),
        "paired": pairs,
        "physical": dict(usage),
        "by_model": {m: totals([r for r in table if r["model"] == m]) for m in MODELS},
        "by_domain": {
            d: totals([r for r in table if r["domain"] == d])
            for d in ("swe", "ml", "math")
        },
    }
    engine.freeze(ROOT / "scores.json", report)
    print(report["totals"], pairs, dict(usage))


if __name__ == "__main__":
    asyncio.run(score())
