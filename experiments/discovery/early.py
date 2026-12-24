"""New functions, same packages. Distinct from the initial transport experiment."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from . import run
from .transport import Diagnostic

ROOT = run.HERE / "early"
TASKS = {
    "click": (
        "formatting.py",
        "measure_table",
        "widths(rows)",
        "Restore Click table measurement. Given a one-pass iterable of pairs of strings, return a tuple of maximum visible string lengths for each column, ignoring ANSI escape codes as in Click. Return an empty tuple on no rows. Probe notation uses a list.",
        "return widths(rows)",
        "from click.formatting import measure_table\ndef call(rows): return list(measure_table(iter(rows)))",
        (([["hi", "ok"], ["a", "four"]],), ([["zz", ""]],), ([["abc", "def"]],)),
        (
            ([],),
            ([["\x1b[31mred\x1b[0m", "ab"]],),
            ([["a", "a"], ["xx", "b"], ["c", "xyz"]],),
            ([["", ""]],),
            ([["ñ", "中中"]],),
            ([["\x1b[1m\x1b[0m", ""]],),
        ),
    ),
    "httpx": (
        "_urls.py",
        "set",
        "assign(query,key,value)",
        "Restore httpx.QueryParams.set. Given a QueryParams instance, string key and primitive value (string, integer, boolean or None), return a new QueryParams replacing ALL values of that key with the new single value at its original key position (append if new). Keep all other values and their order. Use HTTPX primitive string conventions. Do not mutate query. Probe notation uses a query string, the expected result lists pairs from the new and then original queries.",
        "return assign(self,key,value)",
        "from httpx import QueryParams\ndef call(text,k,v):\n    q=QueryParams(text)\n    return [[list(pair) for pair in o.multi_items()] for o in (q.set(k,v),q)]",
        (("a=1&b=2", "a", "r"), ("x=3", "z", 12), ("p=&p=t", "p", "b")),
        (
            ("?q=1&x=%2B", "q", True),
            ("", "enabled", False),
            ("x&x=3&y=4", "y", None),
            ("q=one+two&j=3", "a&b", "x+y"),
            ("v=3&v=4&y=5", "v", 0),
            ("m=8&n=9", "m", ""),
        ),
    ),
}


def reference(case):
    if case == "click":
        from click.formatting import measure_table

        return lambda rows: list(measure_table(iter(rows)))
    from httpx import QueryParams

    def pairs(text, k, v):
        q = QueryParams(text)
        return [[list(pair) for pair in o.multi_items()] for o in (q.set(k, v), q)]

    return pairs


def generate(case):
    def variations(seed):
        if case == "click":
            (rows,) = seed
            yield (rows[::-1],)
            yield (rows + rows[:1],)
            yield (rows[1:] + rows[:1],)
        else:
            text, k, v = seed
            yield text, k, None
            yield text, k, False
            yield text, k.swapcase(), v
            yield text + "&" + text, k, v

    return variations


async def preflight():
    for case, t in TASKS.items():
        p = run.project(case)
        inputs = list(run.panel(run.domain(p)))
        assert inputs and all(x not in inputs and x not in t[6] for x in t[7])
        batch = [*inputs, *t[6], *t[7]]
        for x in batch:
            reference(case)(*x)
        source = "def " + t[2] + ": return " + ("()" if case == "click" else "query")
        answers = await run.observe(p, source, batch)
        assert len(answers) == len(batch) and not (await run.grade(p, source))["ok"]


async def main(action):
    ROOT.mkdir(exist_ok=True)
    with patch.multiple(run, TASKS=TASKS, reference=reference, generate=generate):
        spec = run.manifest()
        spec["script_early"] = run.fingerprint(Path(__file__).read_text())
        spec["observer"] = run.fingerprint(
            Path(__file__).with_name("transport.py").read_text()
        )
        spec["protocol"] += (
            " New methods in two of the same libraries. Include diagnostic on failed public checks."
        )
        path = ROOT / "manifest.json"
        if action == "freeze":
            await preflight()
            run.save(path, spec)
            return
        assert action == "live" and json.loads(path.read_text()) == json.loads(
            json.dumps(spec)
        )
        # Logs are local to each workspace. The shared observer never reads peer actions.
        import contextvars

        actions = contextvars.ContextVar("actions")

        class Trace(Diagnostic):
            @property
            def log(self):
                return actions.get()

        gate = asyncio.Semaphore(4)

        async def job(case, r, m, arm):
            async with gate:
                name = ROOT / f"{case}-{r}-{m}-{arm}.json"
                name.with_suffix(".started").touch(exist_ok=False)
                actions.set([])
                try:
                    row = await run.run_one(case, r, m, arm)
                except Exception as exc:  # noqa: BLE001 -- count infrastructure failures in the denominator
                    row = {"error": type(exc).__name__, "solved": False}
                row["actions"] = actions.get()
                run.save(name, row)
                print(
                    name.name, row["solved"], row.get("experiments"), row.get("error")
                )

        with patch.object(run, "Lab", Trace):
            await asyncio.gather(*(job(*j) for j in spec["jobs"]))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
