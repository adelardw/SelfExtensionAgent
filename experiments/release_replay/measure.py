"""Blind offline scoring of all paired forks, counting protocol failures as losses."""

import asyncio
import json
from collections import Counter
from unittest.mock import patch

from . import adaptive, audit, checks, retry, run, score


async def measure(root, folder):
    plan = adaptive.freeze(folder)
    results = []
    paid = []
    cache = {}
    for model in run.cloud.MODELS:
        for k, c in run.CASES.items():
            raw = retry.validate(
                adaptive.ROOT / "a",
                retry.BASELINE(adaptive.ROOT / "a"),
                model,
                k,
                "body",
                "prefix",
            )["calls"][0]
            prefix = retry.validate(folder, plan, model, k, "body", "prefix")["calls"][
                0
            ]
            assert score.normalize(c, raw["body"]) == prefix["body"]
            assert all(
                prefix[f] == raw[f] for f in ("model", "tokens", "usd", "provider")
            )
            for arm in run.ARMS:
                row = audit.row_with_failures(
                    folder, plan, model, k, "body", arm, prefix
                )
                calls = row["calls"]
                paid.extend(calls[1:])
                answer = row["answer"]
                if answer and (k, answer) not in cache:
                    verdict = await checks.grade(root, c, answer, hidden=True)
                    if "ProcessFailure" in verdict.values():
                        raise RuntimeError(k)
                    cache[k, answer] = verdict
                failed = cache.get((k, answer), {"result": "no proposal passed"})
                result = {
                    "model": model,
                    "task": k,
                    "arm": arm,
                    "passed": not failed,
                    "errors": failed,
                    "interruption": row["failure"],
                    "first_pass": not prefix["bad"],
                    "tokens": sum(x["tokens"] for x in calls),
                    "calls": len(calls),
                    "saved_checks": sum(x.get("reused_failure", False) for x in calls),
                    "exchanges": sum(
                        x["kind"] == "exchange-input" for x in row["events"]
                    ),
                    "depth": max(
                        (x["level"] for x in row["events"] if x["kind"] == "group"),
                        default=0,
                    ),
                    "answer_sha": run.sha((answer or "").encode()),
                }
                results.append(result)
                if answer:
                    print(model, k, arm, failed, flush=True)
    stats = {
        "plan": plan,
        "new_calls": len(paid),
        "tokens": sum(x["tokens"] for x in paid),
        "usd": sum(x["usd"] for x in paid),
        "rows": results,
    }
    print(Counter((r["model"], r["arm"]) for r in results if r["passed"]))
    (folder / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(measure(root, adaptive.ROOT / "c"))
