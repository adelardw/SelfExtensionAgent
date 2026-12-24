"""Audit carried-forward drafts separately from new transport receipts."""

import asyncio
from collections import Counter

from .run import (
    CASES,
    HERE,
    MODELS,
    PROOFS,
    ROOT,
    base,
    engine,
    fingerprint,
    materialize_once,
    plan,
    read,
)


async def main():
    tasks = plan()
    report = []
    costs = Counter()
    for model in MODELS:
        files = {f.stem: read(f) for f in (HERE / model).glob("?" * 64 + ".json")}
        used = set()
        for case in CASES:
            record = read(HERE / model / (case + ".selection.json"))
            old = read(ROOT / model / (case + ".selection.json"))["arms"]["contracts"]
            a = record["arms"]["contracts"]
            first = old["used"][0]
            assert a["used"][0] == first and len(a["used"]) <= 6
            initial = read(ROOT / model / (first + ".json"))
            receipts = [initial] + [files[k] for k in a["used"][1:]]
            used.update(a["used"][1:])
            for k in ("tokens", "cost"):
                assert a[k] == round(sum(row["usage"][k] for row in receipts), 10)
            pick = a["pick"]
            assert all(
                fingerprint(source) == key
                for key, source in record["artifacts"].items()
            )
            assert not pick or pick in a["checks"] and record["public"][pick]
            checks = len(a["checks"])
            if (
                case not in PROOFS
                and len(old["used"]) > 1
                and not any(e["kind"] == "iterator" for e in a["events"])
            ):
                checks += int(
                    bool(materialize_once(initial["source"], tasks[case]["goal"]))
                )
            assert checks <= 10
            verdict = (
                await base.grade(case, record["artifacts"][pick], False) if pick else {}
            )
            report.append(
                {
                    "case": case,
                    "model": model,
                    "domain": tasks[case]["domain"],
                    "pass": bool(verdict.get("ok")),
                    "metrics": verdict.get("metrics"),
                    "public": bool(pick),
                    "tokens": a["tokens"],
                    "cost": a["cost"],
                    "slots": len(a["used"]),
                    "checks": checks,
                    "copied": len(old["used"]) == 1,
                    "waves": [
                        len(e["roles"]) for e in a["events"] if e["kind"] == "wave"
                    ],
                    "joined": sum(
                        e["kind"] == "assemble" and len(e["actors"]) >= 2
                        for e in a["events"]
                    ),
                }
            )
        assert set(files) == used
        for k, r in sorted(files.items()):
            assert r["usage"]["model"] == MODELS[model]["model"]
            costs.update(
                {
                    field: r["usage"][field]
                    for field in ("tokens", "cost", "calls", "failed_requests")
                }
            )
            if r["error"]:
                costs[r["error"]] += 1
    costs["cost"] = round(costs["cost"], 10)
    totals = {
        k: round(sum(r[k] for r in report), 10)
        for k in ("pass", "public", "slots", "checks", "tokens", "cost", "joined")
    }
    engine.freeze(
        HERE / "scores.json",
        {"physical": dict(costs), "rows": report, "totals": totals},
    )
    print(totals, dict(costs), [(r["model"], r["case"]) for r in report if r["pass"]])


if __name__ == "__main__":
    asyncio.run(main())
