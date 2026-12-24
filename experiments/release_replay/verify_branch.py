"""Verify recorded branch outputs and replay one bounded local repair."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from . import adaptive, bounds, checks, fork, run, score
from .diagnose import STRICT


async def main(root):
    await checks.controls(root)
    report = []
    for path in sorted(fork.OUT.glob("*swarm.json")):
        r = score.read(path)
        src = fork.ROOT / "c" / path.name
        assert run.sha(src.read_bytes()) == r["source"]
        old = score.read(src)
        calls = old["calls"][:3] + [r["last"]]
        assert all(sum(x[k] for x in calls) <= run.LIMITS[k] for k in ("tokens", "usd"))
        assert r["last"]["parent"] == r["parent"]
        c = run.CASES[old["task"]]
        result = (
            await checks.grade(root, c, r["last"]["body"])
            if r["last"]["body"]
            else r["last"]["bad"]
        )
        assert "ProcessFailure" not in result.values()
        report.append(
            {
                "task": path.stem,
                "depth": max(e["level"] for e in r["events"] if e["kind"] == "group"),
                "public": result,
                "tokens": r["last"]["tokens"],
                "usd": r["last"]["usd"],
            }
        )
    await bounds.main(root)
    dest = Path(__file__).parent / "branch"
    for row in score.read(dest / "bounds.json"):
        assert "ProcessFailure" not in row["public"].values()
        if row.get("final") == {} and row["case"].split("-")[1] == "log":
            assert not await checks.grade(
                root,
                replace(run.CASES["log"], public=(STRICT,), hidden=()),
                row["code"],
            )
    (dest / "fork.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(main(root))
