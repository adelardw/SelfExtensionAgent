"""Fresh hidden grading, checks of the receipts and paired summaries."""

import asyncio
import json
from collections import Counter

from ..run import ARMS, CASES, MODELS, ROOT, engine, fingerprint, fixtures, suite


def read(path):
    return json.loads(path.read_bytes())


async def score(root):
    domain = read(ROOT / "manifest.json")["tasks"]
    rows = []
    requests = Counter()
    problems = Counter()
    providers = Counter()
    mechanisms = Counter()
    for model, config in MODELS.items():
        folder = root / model
        files = {f.stem: read(f) for f in folder.glob("?" * 64 + ".json")}
        used = set()
        for ref, data in sorted(files.items()):
            u = data["usage"]
            assert u["model"] == config["model"]
            assert u["calls"] == 1 or (
                not u["calls"] and u["failed_requests"] and not data["source"]
            )
            assert (
                u["cost"] <= config["max_cost_usd"]
                and u["tokens"] <= config["max_total_tokens"]
            )
            requests.update(
                {
                    k: u[k]
                    for k in (
                        "cost",
                        "tokens",
                        "calls",
                        "failed_requests",
                        "cost_estimated",
                    )
                }
            )
            providers.update(u["endpoints_used"])
            if data["error"]:
                problems[data["error"]] += 1
        for case in CASES:
            record = read(folder / (case + ".selection.json"))
            for ref, source in record["artifacts"].items():
                assert ref == fingerprint(source)
            assert set(record["arms"]) == set(ARMS)
            assert len({a["used"][0] for a in record["arms"].values()}) == 1
            results = {}
            for arm, a in record["arms"].items():
                assert len(a["used"]) <= 6 and len(a["checks"]) <= 10
                used.update(a["used"])
                assert a["tokens"] == sum(
                    files[k]["usage"]["tokens"] for k in a["used"]
                )
                assert a["cost"] == round(
                    sum(files[k]["usage"]["cost"] for k in a["used"]), 10
                )
                pick = a["pick"]
                if pick:
                    assert pick in a["checks"] and record["public"][pick]
                    if pick not in results:
                        results[pick] = await suite.grade(
                            case, record["artifacts"][pick], False
                        )
                else:
                    assert all(not record["public"][k] for k in a["checks"])
                result = results.get(pick, {})
                events = a["events"]
                groups = [e for e in events if e["kind"] == "group"]
                depth = max([0] + [e["level"] for e in groups])
                if arm == "recursive":
                    assert sum(len(g["roles"]) for g in groups) == len(a["used"]) - 1
                    mechanisms.update(e["kind"] for e in events)
                    mechanisms["peer_reports"] += sum(g["peer"] for g in groups)
                    mechanisms["nested"] += int(depth >= 2)
                    mechanisms["nested_groups"] += sum(
                        g["level"] >= 2 and len(g["roles"]) > 1 for g in groups
                    )
                    mechanisms["parallel_groups"] += sum(
                        len(g["roles"]) > 1 for g in groups
                    )
                    parents = {"main": None}
                    for g in groups:
                        if (
                            g["peer_actor"]
                            and parents.get(g["peer_actor"]) == parents[g["source"]]
                            and g["source"] != "main"
                        ):
                            mechanisms["sibling_reports"] += 1
                        for _ in g["roles"]:
                            parents["a" + str(len(parents))] = g["parent"]
                rows.append(
                    {
                        "model": model,
                        "task": case,
                        "domain": domain[case]["domain"],
                        "arm": arm,
                        "public": bool(pick),
                        "pass": bool(result.get("ok")),
                        "slots": len(a["used"]),
                        "checks": len(a["checks"]),
                        "cost": a["cost"],
                        "tokens": a["tokens"],
                        "depth": depth,
                        "metrics": result.get("metrics"),
                        "axioms": result.get("axioms"),
                        "errors": sum(bool(files[k]["error"]) for k in a["used"]),
                    }
                )
        assert set(files) == used

    def totals(sub):
        return {
            arm: {
                k: round(sum(r[k] for r in sub if r["arm"] == arm), 10)
                for k in [
                    "pass",
                    "public",
                    "slots",
                    "tokens",
                    "cost",
                    "checks",
                    "errors",
                ]
            }
            for arm in ARMS
        }

    pairs = {}
    for arm in ["solo", "flat"]:
        deltas = Counter()
        for name in CASES:
            for m in MODELS:
                a = {
                    r["arm"]: r["pass"]
                    for r in rows
                    if r["task"] == name and r["model"] == m
                }
                deltas[str(int(a["recursive"]) - int(a[arm]))] += 1
        pairs[arm] = dict(deltas)
    summary = {
        "rows": rows,
        "totals": totals(rows),
        "by_model": {m: totals([r for r in rows if r["model"] == m]) for m in MODELS},
        "by_domain": {
            d: totals([r for r in rows if r["domain"] == d])
            for d in ("swe", "ml", "math")
        },
        "physical": dict(requests),
        "errors": dict(problems),
        "providers": dict(providers),
        "mechanisms": dict(mechanisms),
        "paired": pairs,
    }
    engine.freeze(root / "scores.json", summary)
    print(
        summary["totals"],
        summary["physical"],
        summary["mechanisms"],
        summary["errors"],
        summary["paired"],
    )
    print([(r["model"], r["task"], r["arm"]) for r in rows if r["pass"]])


if __name__ == "__main__":
    with fixtures():
        asyncio.run(score(ROOT))
