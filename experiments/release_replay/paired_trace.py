"""Last-slot comparison from identical archived prefixes, no hidden feedback."""
import asyncio
import json
import random
from unittest.mock import patch

import httpx

from . import adaptive, checks, run, score

OUT = adaptive.ROOT / "paired_trace"
# Only report line numbers inside the target and public example, never values.
TRACE = adaptive.DRIVER.replace(
    "errors[str(i)]=type(exc).__name__",
    """tb=exc.__traceback__
        target=example=0
        while tb:
            if tb.tb_frame.f_code is f.__code__:
                target=tb.tb_lineno-f.__code__.co_firstlineno
            elif tb.tb_frame.f_code.co_filename=='<string>':
                example=tb.tb_lineno
            tb=tb.tb_next
        errors[str(i)]='T'+str(target)+'E'+str(example)
        errors[str(i)]=errors[str(i)].translate(str.maketrans('0123456789','abcdefghij'))""",
)


def select(c, prefix):
    eligible = [r for r in prefix if r["body"] and r["bad"]
                and "ProcessFailure" not in r["bad"].values()
                and not checks.problem(c, r["body"])]
    return min(reversed(eligible), key=lambda r: len(r["bad"]), default=None)


async def compare(client, root, path):
    d = score.read(path)
    if len(d["calls"]) != 4:
        return
    prefix = d["calls"][:3]
    c = run.CASES[d["task"]]
    donor = select(c, prefix)
    if not donor:
        return
    with patch.object(checks, "DRIVER", TRACE):
        lines = await checks.grade(root, c, donor["body"])
    lines = {k: v.translate(str.maketrans("abcdefghij","0123456789"))
             if v.startswith("T") and "E" in v else v for k,v in lines.items()}
    if set(lines) != set(donor["bad"]) or "ProcessFailure" in lines.values():
        print(path.stem, "unreproducible", lines)
        return
    order = ["plain", "trace"]
    random.Random(path.stem).shuffle(order)
    for arm in order:
        dest = OUT / (path.stem + "-" + arm + ".json")
        if dest.exists():
            continue
        meter = run.cloud.Meter(client, d["model"])
        meter.calls.extend(prefix)
        packet = {"draft": donor["body"], "instruction": "Preserve passing cases."}
        if arm == "trace":
            packet["instruction"] += (
                " Sandbox trace of this draft. T is the failing body line, "
                "E the public test line, 0 means outside. Trace by test index: "
                + json.dumps(lines) + ". Fix the cause, not the symptoms."
            )

        def edit(*args):
            return "edit", donor["body"], "Correct this draft with minimal line edits.", donor["bad"]

        with patch.object(adaptive, "route", edit):
            try:
                async with asyncio.timeout(run.LIMITS["seconds"] - d["elapsed"]):
                    row = await adaptive.propose(meter, root, c, "edit", packet, "last")
            except (run.cloud.Halt, TimeoutError):
                print(path.stem, arm, meter.failure or "timeout")
                return False
        record = dict(prefix=run.sha(json.dumps(prefix, sort_keys=True).encode()),
                      arm=arm, donor=donor["actor"], prior=donor["bad"],
                      trace=lines, call=row)
        dest.write_text(json.dumps(record, indent=2)+"\n")
        print(path.stem, arm, row["bad"])


async def main():
    from src.llm.llm import api_key

    OUT.mkdir(exist_ok=True)
    async with httpx.AsyncClient(headers={"Authorization": "Bearer " + api_key()},
                                 trust_env=False, timeout=42) as client:
        with checks.runtime() as root, patch.dict(run.cloud.LIMITS, run.LIMITS), patch.object(checks, "DRIVER", adaptive.DRIVER):
            for path in sorted((adaptive.ROOT / "c").glob("*swarm.json")):
                if await compare(client, root, path) is False:
                    return
            for path in sorted(OUT.glob("*.json")):
                r = score.read(path)
                if not r["call"]["bad"]:
                    c = run.CASES[path.name.split("-")[1]]
                    r["final"] = await checks.grade(root, c, r["call"]["body"], hidden=True)
                    path.write_text(json.dumps(r, indent=2)+"\n")
                    print(path.stem, "final", r["final"])


if __name__ == "__main__":
    asyncio.run(main())
