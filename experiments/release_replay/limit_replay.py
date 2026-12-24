"""Offline replay of the production proposal against archived public examples."""
import asyncio
import json
import re
from dataclasses import replace
from textwrap import dedent, indent
from unittest.mock import patch

from src.harness.threshold import propose
from . import adaptive, checks, run, score
from .diagnose import STRICT


async def grade(row, *args, **kwargs):
    result = await checks.grade(*args, **kwargs)
    if "ProcessFailure" in result.values():
        row["process_retries"] = row.get("process_retries", 0) + 1
        result = await checks.grade(*args, **kwargs, debug=True)
    return result


async def replay(root):
    rows = []
    for path in sorted((adaptive.ROOT / "c").glob("*-*.json")):
        record = score.read(path)
        calls = record["calls"]
        if len(calls) != 4 or record["arm"] == "prefix":
            continue
        c = run.CASES[record["task"]]
        public = re.sub(r"\bf\(", c.name + "(", "\n".join(c.public))
        row = {"case": path.stem, "attempted": False}
        rows.append(row)
        for x in sorted(calls[:3], key=lambda x: len(x["bad"])):
            if not x["body"] or not x["bad"] or "ProcessFailure" in x["bad"].values():
                continue
            candidate = propose(score.region(c), indent(x["body"], "    "), "", public)
            if not candidate:
                continue
            body = dedent(candidate)
            if any(adaptive.key(body) == adaptive.key(y["body"]) for y in calls[:3]):
                continue
            row.update(attempted=True, parent=x["actor"])
            row["public"] = await grade(row, root, c, body)
            if not row["public"]:
                row["hidden"] = await grade(row, root, c, body, hidden=True)
                if record["task"] == "log":
                    extra = replace(c, public=(STRICT,), hidden=())
                    row["strict"] = await grade(row, root, extra, body)
            print(row)
            break
    print(len(rows), "branches")
    (run.HERE / "limit" / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", adaptive.DRIVER):
        asyncio.run(replay(root))
