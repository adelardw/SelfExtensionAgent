"""Recheck false positives and separate policy rejections from executable failures."""

import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.project_compare.evaluate import validate

from .run import CASES, HERE, OUT, jobs, projects, read


async def evaluate():
    labels = read(HERE / "grades.json")["checks"]
    records = {}
    for task, m, arm in jobs():
        key = f"{task}-{m}-{arm}"
        r = read(OUT / (key + ".json"))
        if not r["public"]:
            continue
        sha = r["final"]
        body = r["candidates"][sha]
        c = CASES[task]

        async def verify(hidden, case=c, source=body):
            with TemporaryDirectory() as d:
                return await projects.graded(case, source, hidden, Path(d).resolve())

        policy = validate(
            SimpleNamespace(
                domain="math" if c.domain == "lean" else "swe", case=c.repo
            ),
            body,
        )
        if policy:
            kind = "policy"
        elif not (await verify(False))["ok"]:
            kind = "public_replay_failed"
        else:
            result = await verify(True)
            if result["ok"] != labels[task][sha]["ok"]:
                raise RuntimeError("unstable label", key)
            failed = re.findall(
                r"^([a-zA-Z.]+(?:Error|Exception|Unfeasible))\b", result["output"], re.MULTILINE
            )
            kind = (
                "verified"
                if result["ok"]
                else failed[-1]
                if failed
                else "other_failure"
            )
        records[key] = {"digest": sha, "outcome": kind}
    return {
        "by_cell": records,
        "summary": dict(Counter(r["outcome"] for r in records.values())),
    }


if __name__ == "__main__":
    result = asyncio.run(evaluate())
    path = HERE / "diagnosis.json"
    if path.exists() and read(path) != result:
        raise RuntimeError("diagnosis changed")
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(result["summary"])
