"""Audit two linked runs. An interrupted fork counts as unsolved, never disappears."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import retry, run, score


def row_with_failures(folder, plan, model, key, mode, arm, prefix=None):
    item = score.read(folder / f"{model}-{key}-{mode}-{arm}.json")
    if not item["failure"]:
        return retry.validate(folder, plan, model, key, mode, arm, prefix)
    assert (item["model"], item["task"], item["mode"], item["arm"], item["plan"]) == (
        model,
        key,
        mode,
        arm,
        plan,
    )
    calls = item["calls"]
    assert item["answer"] is None and prefix is not None and calls[0] == prefix
    assert (
        len(calls) <= run.LIMITS["calls"] and item["elapsed"] <= run.LIMITS["seconds"]
    )
    assert calls[-1]["status"] == item["failure"]
    assert all(
        c["bad"]
        and c["status"] == "ok"
        and c["model"].startswith(run.cloud.MODELS[model][0])
        for c in calls[:-1]
    )
    assert all(sum(x[v] for x in calls) <= run.LIMITS[v] for v in ("tokens", "usd"))
    return item


def summarize(folder, result):
    incomplete = []
    signals = Counter()
    depth = Counter()
    for r in result["rows"]:
        for a in run.ARMS:
            name = f"{r['model']}-{r['task']}-{r['mode']}-{a}"
            x = score.read(folder / (name + ".json"))
            if x["failure"]:
                incomplete.append([name, x["failure"]])
            for event in x["events"]:
                signals[event["kind"]] += 1
                if event["kind"] == "group":
                    depth[event["level"]] += 1
            r[a]["process_errors"] = sum(
                "ProcessFailure" in c.get("bad", {}).values() for c in x["calls"]
            )
    result.update(interruptions=incomplete, events=signals, depth=depth)
    print(
        folder.name,
        result["calls"],
        result["tokens"],
        result["cost"],
        incomplete,
        depth,
    )
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


async def audit(original, follow, root):
    for model in run.cloud.MODELS:
        for key, c in run.CASES.items():
            name = f"{model}-{key}-body-prefix.json"
            a = score.read(original / name)["calls"][0]
            b = score.read(follow / name)
            assert b["original_sha"] == run.sha(a["body"].encode())
            assert b["calls"][0]["body"] == score.normalize(c, a["body"])
            for field in ("tokens", "usd", "model", "provider", "input", "output"):
                assert b["calls"][0][field] == a[field]
    with patch.object(score, "validate", row_with_failures):
        for folder in (original, follow):
            result = await score.score(folder, root)
            summarize(folder, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("follow", type=Path)
    args = parser.parse_args()
    with run.runtime() as root:
        asyncio.run(audit(args.original, args.follow, root))
