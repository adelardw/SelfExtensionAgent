"""Offline diagnostic only. No model calls, no execution outside the grader."""
import asyncio
import json
import re
from unittest.mock import patch

from . import adaptive, checks, run, score
from .paired_trace import TRACE


async def main(root):
    output = []
    for path in sorted((adaptive.ROOT / "c").glob("*swarm.json")):
        d = score.read(path)
        c = run.CASES[d["task"]]
        seen = {}
        rows = []
        for x in d["calls"]:
            body = x["body"]
            if not x["bad"] or not body or checks.problem(c, body):
                continue
            key = adaptive.key(body)
            duplicate = seen.get(key)
            if duplicate:
                trace = duplicate["trace"]
            else:
                trace = await checks.grade(root, c, body, debug=True)
                trace = {k: v.translate(str.maketrans("abcdefghij","0123456789"))
                         if re.fullmatch("T[a-j]+E[a-j]+",v) else v for k,v in trace.items()}
            row = dict(actor=x["actor"], errors=x["bad"], trace=trace, tokens=x["tokens"],
                       duplicate=duplicate["actor"] if duplicate else None)
            rows.append(row)
            seen.setdefault(key, row)
        if rows:
            print(path.stem, [(r["actor"],r["trace"],r["duplicate"]) for r in rows])
            output.append(dict(case=path.stem, rows=rows))
    (run.HERE/"trace_audit.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", TRACE):
        asyncio.run(main(root))
