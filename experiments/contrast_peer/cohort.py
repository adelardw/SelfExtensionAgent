"""Disjoint extension to the entire remaining compatible release subset."""

import ast
import asyncio
import json
import warnings
from pathlib import Path
from experiments.contrast_repair.dataset import g, score, encode, check

HERE = Path(__file__).resolve().parent


def pool():
    earlier = {
        k
        for sub in ("", "replication", "prospective")
        for k, _ in json.loads((g.HERE / sub / "plan.json").read_text())["jobs"]
    }
    out = {}
    for name in g.SOURCES:
        for r in g.records(name):
            k = r["task_id"].replace("/", "_")
            if (
                k in earlier
                or r["atol"]
                or not 3 <= len(r["base_input"]) <= 42
                or len(r["prompt"]) > 1300
                or len(g.split(r)[1]) < 18
                or len(r["plus_input"]) < 50
            ):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(r["prompt"] + r["canonical_solution"])
            if sum(isinstance(n, ast.FunctionDef) for n in tree.body) == 1:
                out[k] = r
    return out


async def prepare():
    score.require_integrity()
    sem = asyncio.Semaphore(3)
    control = {}
    public = {}

    async def work(k, r):
        async with sem:
            x, h = g.split(r)
            try:
                json.dumps([x, h], allow_nan=False)
            except ValueError:
                control[k] = ["nonfinite-input"]
                return
            fn = r["entry_point"]
            source = r["prompt"] + r["canonical_solution"]
            a, y = await score.execute(source, fn, x)
            b, z = await score.execute(source, fn, h)
            status = [a, b]
            if y and z:
                probes = list(zip(x, y, strict=True))
                for panel in [probes, list(zip(h, z, strict=True))]:
                    state, out = await check(k, fn, source, panel)
                    status.append(state if all(out) else "unstable")
                if status == ["ok", "ok", "checked", "checked"]:
                    public[k] = dict(
                        fn=fn, prompt=r["prompt"], tests=encode(probes), held=len(h)
                    )
            control[k] = status

    await asyncio.gather(*(work(k, r) for k, r in pool().items()))
    print("screened", len(control), "eligible", len(public))
    for name, obj in [("control", control), ("public", public)]:
        path = HERE / (name + ".json")
        if not path.exists():
            g.write(path, obj)
        elif json.loads(path.read_text()) != obj:
            raise ValueError("control drift")


if __name__ == "__main__":
    asyncio.run(prepare())
