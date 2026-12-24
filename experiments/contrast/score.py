"""Run each submission in a fresh clean-room process. No network or model calls."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from experiments.project_compare.evaluate import validate
from src.coding.harness import Workspace
from src.security.integrity import require_integrity

from .generate import HERE, cases, message, plan, sha, split

# Return literals as a closed tagged format. No eval, pickle or source import on host.
DRIVER = """
import json, sys, math
sys.path.insert(0,'.')
from attempt import ENTRY as target
def encode(x):
    if type(x) in (str,int,bool,type(None)):
        return x
    if type(x) is float and math.isfinite(x):
        return x
    if type(x) in (tuple,list,set,frozenset):
        return [type(x).__name__,[encode(y) for y in x]]
    if type(x) is dict:
        return ['dict',[[encode(k),encode(v)] for k,v in x.items()]]
    raise ValueError()
out=[]
for x in json.load(open("inputs.json")):
    try:
        out.append([encode(target(*x))])
    except Exception:
        out.append([])
with open(sys.argv[1],"x") as f:
    json.dump(out,f,allow_nan=False)
"""


def decode(x, depth=0):
    if depth > 40:
        raise ValueError("depth")
    if type(x) in (str, bool, int, float, type(None)):
        return x
    tag, args = x

    def sub(v):
        return decode(v, depth + 1)

    if tag == "dict":
        return {sub(k): sub(v) for k, v in args}
    return {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[tag](
        map(sub, args)
    )


async def execute(source, fn, inputs):
    if not fn.isidentifier() or validate(
        SimpleNamespace(domain="swe", case=""), source
    ):
        return "invalid", None
    with tempfile.TemporaryDirectory() as d:
        path = Path(d).resolve()
        (path / "attempt.py").write_text(source)
        (path / "inputs.json").write_text(json.dumps(inputs, allow_nan=False))
        (path / "check.py").write_text(DRIVER.replace("ENTRY", fn))
        ws = Workspace(path, path / ".sea" / "logs", {})
        try:
            dest = ws.scratch / "results.json"
            result = await ws.command(
                [sys.executable, "-I", "-B", "check.py", str(dest)],
                timeout=6,
                clean_room=True,
            )
            if result.get("denied") or "sandbox_apply" in result["output"]:
                raise RuntimeError("no sandbox")
            if (
                not result["ok"]
                or dest.is_symlink()
                or not dest.is_file()
                or dest.stat().st_size > 5000000
            ):
                return "timeout" if result.get("timed_out") else "process", None
            try:
                raw = json.loads(dest.read_bytes())
                if (
                    type(raw) is not list
                    or len(raw) != len(inputs)
                    or any(type(x) is not list or len(x) != 1 for x in raw)
                ):
                    return "exception", None
                return "ok", [decode(x[0]) for x in raw]
            except (TypeError, KeyError, ValueError, RecursionError, OverflowError):
                return "malformed", None
        finally:
            ws._scratch.cleanup()


def matrix(outputs):
    return [
        None
        if row is None
        else [
            next(
                j
                for j, other in enumerate(outputs)
                if other is not None and other[t] == x
            )
            for t, x in enumerate(row)
        ]
        for row in outputs
    ]


async def task(k, r, models, control):
    probes, holdout = split(r)
    fn = r["entry_point"]
    reference = r["prompt"] + r["canonical_solution"]
    a, public = await execute(reference, fn, probes)
    b, hidden = await execute(reference, fn, holdout)
    result = {"control": [a, b], "sizes": [len(probes), len(holdout)], "banks": {}}
    if control or public is None or hidden is None:
        return result
    for m in models:
        bank = {"receipts": [], "status": [], "held_matches": []}
        outputs = []
        for role in range(3):
            f = HERE / "bank" / f"{k}-{m}-{role}.json"
            if not f.exists():
                raise RuntimeError("Incomplete bank")
            call = json.loads(f.read_text())
            if (call["task"], call["model"], call["role"], call["request"]) != (
                k,
                m,
                role,
                sha(json.dumps(message(r, role)).encode()),
            ):
                raise RuntimeError("record mismatch")
            bank["receipts"].append(sha(f.read_bytes()))
            source = call["source"]
            status, out = await execute(source, fn, probes)
            state, values = (
                await execute(source, fn, holdout)
                if out is not None
                else ("skipped", None)
            )
            outputs.append(out)
            bank["status"].append([status, state])
            bank["held_matches"].append(values == hidden)
        bank["classes"] = matrix(outputs + [public])
        result["banks"][m] = bank
    return result


async def main(control):
    require_integrity()
    design = plan()
    if not control and design != json.loads((HERE / "plan.json").read_text()):
        raise RuntimeError("plan changed")
    sem = asyncio.Semaphore(3)

    async def work(k, r):
        async with sem:
            row = await task(k, r, design["models"], control)
            if row["control"] != ["ok", "ok"]:
                print(k, row["control"], flush=True)
            return k, row

    rows = dict(await asyncio.gather(*(work(k, r) for k, r in cases().items())))
    path = HERE / ("controls.json" if control else "grades.json")
    data = json.dumps(rows, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text() != data:
        raise RuntimeError("grade drift")
    if not path.exists():
        path.write_text(data)
    print("verified", len(rows))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] == ["controls"]))
