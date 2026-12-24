"""Re-execute selected answers after generation, never select on hidden checks."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from textwrap import dedent, indent

from src.harness.body_edit import Region

from .run import ARMS, CASES, LIMITS, MODES, cloud, freeze, grade, runtime, sha


def read(path):
    return json.loads(path.read_text())


def region(c):
    header, body = c.code()
    return Region(c.path, header + "\n", indent(body, "    "), "    ")


def normalize(c, body):
    r = region(c)
    try:
        edit = r.replacement(body)
        r.validate(edit)
        return dedent(edit["new"])
    except (ValueError, SyntaxError, RecursionError):
        return ""


def validate(folder, plan, model, k, mode, arm, prefix=None):
    path = folder / f"{model}-{k}-{mode}-{arm}.json"
    row = read(path)
    assert row["plan"] == plan and (
        row["model"],
        row["task"],
        row["mode"],
        row["arm"],
    ) == (model, k, mode, arm)
    calls = row["calls"]
    assert 1 <= len(calls) <= LIMITS["calls"]
    assert not row["failure"] and all(
        x["status"] == "ok" and x["model"].startswith(cloud.MODELS[model][0])
        for x in calls
    )
    assert all(sum(x[v] for x in calls) <= LIMITS[v] for v in ("tokens", "usd"))
    assert row["elapsed"] <= LIMITS["seconds"]
    if prefix is not None:
        assert calls[0] == prefix and all(x["bad"] for x in calls[:-1])
        assert row["answer"] == (None if calls[-1]["bad"] else calls[-1]["body"])
    return row


async def score(folder, root):
    retry = (folder / "retry.json").exists()
    if retry:
        from .retry import freeze as frozen_retry

        plan = frozen_retry(folder)
    else:
        plan = freeze(folder)
    seen = {}

    async def verify(k, b):
        if not b:
            return ["unavailable"]
        if (k, b) not in seen:
            verdict = await grade(root, CASES[k], b, hidden=True)
            if "ProcessFailure" in verdict.values():
                # Infrastructure errors do not establish correctness or a failing assertion.
                verdict = await grade(root, CASES[k], b, hidden=True)
                if "ProcessFailure" in verdict.values():
                    raise RuntimeError(f"Unresolved process failure in {k}")
            seen[k, b] = verdict
        return list(seen[k, b])

    results = []
    paid = []
    for model in cloud.MODELS:
        for k, c in CASES.items():
            for mode in ("body",) if retry else MODES:
                prefix = validate(folder, plan, model, k, mode, "prefix")["calls"][0]
                if not retry:
                    paid.append(prefix)
                first = prefix["body"]
                raw = await verify(k, first)
                normal = normalize(c, first) if mode == "body" else first
                after = await verify(k, normal)
                item = {
                    "model": model,
                    "task": k,
                    "mode": mode,
                    "first": not raw,
                    "first_normalized": not after,
                    "changed": first != normal,
                    "prefix_tokens": prefix["tokens"],
                }
                for arm in ARMS:
                    row = validate(folder, plan, model, k, mode, arm, prefix)
                    calls = row["calls"]
                    paid.extend(calls[1:])
                    bad = await verify(k, row["answer"])
                    item[arm] = {
                        "ok": not bad,
                        "public": bool(row["answer"]),
                        "failed": bad,
                        "calls": len(calls),
                        "tokens": sum(x["tokens"] for x in calls),
                        "cost": sum(x["usd"] for x in calls),
                        "sha": sha((row["answer"] or "").encode()),
                    }
                results.append(item)
                print(
                    model,
                    k,
                    mode,
                    *(int(item[f]) for f in ("first", "first_normalized")),
                    *(int(item[a]["ok"]) for a in ARMS),
                    flush=True,
                )
    stats = {
        "plan": plan,
        "calls": len(paid),
        "tokens": sum(x["tokens"] for x in paid),
        "cost": sum(x["usd"] for x in paid),
        "checks": len(seen),
        "rows": results,
    }
    for model in cloud.MODELS:
        for mode in ("body",) if retry else MODES:
            rows = [r for r in results if r["model"] == model and r["mode"] == mode]
            print(
                model,
                mode,
                sum(x["first"] for x in rows),
                sum(x["first_normalized"] for x in rows),
                [
                    (
                        a,
                        sum(x[a]["ok"] for x in rows),
                        sum(x[a]["tokens"] for x in rows),
                    )
                    for a in ARMS
                ],
            )
    print(Counter((x["solo"]["ok"], x["swarm"]["ok"]) for x in results))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with runtime() as root:
        stats = asyncio.run(score(args.folder, root))
    (args.folder / "score.json").write_text(json.dumps(stats, indent=2) + "\n")
