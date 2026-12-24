"""Seal all first and second actions before checking any withheld execution."""

import asyncio
import json
import sys
from .cohort import HERE, pool, g, score, check
from .run import plan, CALLS, BLOCKS, assignment, digest


def seal(data):
    if plan(data) != json.loads((HERE / "plan.json").read_bytes()):
        raise ValueError("plan")
    files = set()
    for k, d in data.items():
        for m in g.MODELS:
            path = BLOCKS / f"{k}-{m}.json"
            block = json.loads(path.read_bytes())
            gate = block["gate"]
            if gate != json.loads(path.with_suffix(".gate").read_bytes()):
                raise ValueError("gate")
            files.update([path, path.with_suffix(".gate")])
            for h in [gate["seed"], *gate["order"]]:
                call = CALLS / f"{k}-{m}-{h}.json"
                files.add(call)
                if h == gate["seed"]:
                    r = json.loads(call.read_bytes())
                    arms = assignment(k, d, gate["status"], gate["passed"], r["source"])
                    assert gate["requests"] == (
                        {a: digest(msg) for a, msg in arms.items()} if arms else {}
                    )
            assert (
                set(gate["order"])
                == set(block["results"])
                == set(gate["requests"].values())
            )
    if set(CALLS.iterdir()) | set(BLOCKS.iterdir()) != files:
        raise ValueError("incomplete")
    return {str(f.relative_to(HERE)): g.sha(f.read_bytes()) for f in files}


async def grade(data):
    stored = json.loads((HERE / "seal.json").read_bytes())
    if seal(data) != stored:
        raise ValueError("drift")
    tasks = pool()
    sem = asyncio.Semaphore(3)

    async def work(k, d):
        async with sem:
            r = tasks[k]
            x, h = g.split(r)
            st, y = await score.execute(
                r["prompt"] + r["canonical_solution"], d["fn"], h
            )
            if st != "ok" or len(y) != d["held"]:
                raise ValueError("bad audit control")
            tests = list(zip(h, y, strict=True))
            assert not set(map(repr, x)).intersection(map(repr, h))
            out = {}
            for m in g.MODELS:
                b = json.loads((BLOCKS / f"{k}-{m}.json").read_bytes())
                records = {b["gate"]["seed"]: b["gate"], **b["results"]}
                for key, rec in records.items():
                    if rec["status"] == "checked" and all(rec["passed"]):
                        name = f"{k}-{m}-{key}"
                        row = json.loads((CALLS / (name + ".json")).read_bytes())
                        status, flags = await check(k, d["fn"], row["source"], tests)
                        out[name] = dict(
                            status=status, passed=sum(flags), total=len(flags)
                        )
            return out

    result = {
        k: r
        for row in await asyncio.gather(*(work(k, d) for k, d in data.items()))
        for k, r in row.items()
    }
    path = HERE / "grades.json"
    if not path.exists():
        g.write(path, result)
    elif result != json.loads(path.read_bytes()):
        raise ValueError("grade drift")
    print("audit panels", len(result))


if __name__ == "__main__":
    data = json.loads((HERE / "public.json").read_bytes())
    if sys.argv[1:] == ["seal"]:
        g.write(HERE / "seal.json", seal(data))
    elif sys.argv[1:] == ["grade"]:
        asyncio.run(grade(data))
    else:
        raise ValueError("phase")
