"""Offline diagnostic only. Freeze interventions before opening independent grades."""

import asyncio
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from experiments.field_trial.checks import copy_deps, grade
from experiments.stress_policy import audit, holdout, numeric
from experiments.stress_policy import run as first
from src.harness import crosscheck, information, stress

from .run import BASE, run

PANELS = (first, holdout, numeric)


async def numeric_trial(c, source, runtime):
    """Call the actual search with a public-only preview and no model capacity."""
    events = []

    async def execute(*args, **kwargs):
        return {"ok": True, "output": "fixture\n" + c.public}

    async def call(fn):
        return await fn()

    ws = NS(prepare_probe_dependencies=copy_deps, execute=execute)
    owner = NS(
        ws=ws,
        control=NS(call=call, deadline_at=None),
        parent_reserve=2000,
        scheduler=NS(remaining=0),
        policy=NS(budget=NS(auxiliary_left=0, packet=lambda: {"remaining": 2000})),
    )
    s = NS(
        o=owner,
        verification=NS(current=lambda _: True, fixture=("public.py", "hash")),
        task=c.goal(),
        current=lambda: True,
        stress=True,
        information=True,
        capacity=lambda: 0,
        contract=(c.target,),
        path=c.target,
        mark_disputed=set().add,
        digest_seen=lambda code: code == source,
        passing=[source],
        record=lambda kind, **kw: events.append(dict(kind=kind, **kw)),
    )

    async def evaluate(actor, code):
        if (await grade(c, code, False, runtime))["ok"]:
            s.passing.append(code)

    s.evaluate = evaluate
    result = await crosscheck.compare(s, source)
    test = next((x for x in events if x["kind"] == "stress-test"), {})
    return result, {
        "signals": len(test.get("signals", [])),
        "measured": test.get("available", False),
        "changed": result != source,
        "digest": run.core.fingerprint(result),
    }


def contrast(inputs, rows):
    """A counterfactual pool of archived behaviors, across arms and models."""
    pairs = list(combinations(rows, 2))
    results = []
    for a, b in pairs:
        disputed = [
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            if not crosscheck.close(x, y)
        ]
        if not disputed:
            continue
        old = sorted(disputed, key=lambda i: len(inputs[i]))[:2]
        new = information.select(inputs, rows, disputed)
        run.demand(new is not None, "selector abstained")

        def metrics(indices):
            return dict(
                separated=sum(
                    any(not crosscheck.close(p[i], q[i]) for i in indices)
                    for p, q in pairs
                ),
                bytes=len(json.dumps([inputs[i] for i in indices]).encode()),
            )

        old, new_row = metrics(old), metrics(new.indices)
        run.demand(
            new_row["separated"] == new.separated and new_row["bytes"] == new.cost,
            "selector mismatch",
        )
        results.append({"shortest": old, "coverage": new_row})
    return results


async def replay(runtime):
    run.demand(run.core.inspect()["status"] == "verified", "integrity")
    raw_hashes = set()
    trials = {}
    decisions = []
    designs = []
    for panel in PANELS:
        for name, c in panel.CASES.items():
            if c.domain == "lean":
                continue
            spec = crosscheck.panel(c.goal(), c.public)
            if not spec:
                continue
            spec = stress.extend(spec)
            measured = []
            hashes = []
            for path in sorted(panel.ROOT.glob(f"{name}-*-*.json")):
                raw = run.read(path)
                if not raw["public"]:
                    continue
                key = run.core.fingerprint(raw)
                run.demand(key not in raw_hashes, "duplicate")
                raw_hashes.add(key)
                if c.domain == "ml":
                    result, row = await numeric_trial(c, raw["answer"], runtime)
                    decisions.append(dict(hash=key, case=name, **row))
                    trials[key] = (c, result)
                else:
                    s = NS(
                        current=lambda: True,
                        verification=NS(current=lambda _: True),
                        o=NS(ws=NS()),
                    )
                    row = await crosscheck.measure(s, spec, raw["answer"])
                    if row is not None:
                        hashes.append(key)
                        if not any(crosscheck.close(row, z) for z in measured):
                            measured.append(row)
            if c.domain == "swe":
                designs.append(
                    dict(
                        case=name,
                        hashes=hashes,
                        distinct=len(measured),
                        comparisons=contrast(spec.inputs, measured),
                    )
                )
            print(name, len(trials), len(measured), flush=True)
    source = run.core.fingerprint(run.core.source_hashes())
    run.core.freeze(
        BASE / "decisions.json",
        dict(
            source=source,
            script=run.core.fingerprint(Path(__file__).read_text()),
            hashes=sorted(raw_hashes),
            numeric=decisions,
            designs=designs,
        ),
    )
    audit.check()
    audit.holdout_check()
    audit.numeric_check()
    labels = {
        r["hash"]: r["grade"]
        for p in PANELS
        for r in run.read(p.ROOT / "scores.json")["rows"]
    }
    run.demand(raw_hashes <= labels.keys(), "archive mismatch")
    results = []
    for row in decisions:
        key = row["hash"]
        c, result = trials[key]
        after = (
            (await grade(c, result, True, runtime))["ok"]
            if row["changed"]
            else labels[key]
        )
        results.append(dict(hash=key, before=labels[key], after=after))
    run.core.freeze(
        BASE / "replay.json",
        dict(
            results=results,
            decisions=run.core.fingerprint(run.read(BASE / "decisions.json")),
        ),
    )
    print(Counter((z["before"], z["after"]) for z in results))


async def main():
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        await replay(runtime)


if __name__ == "__main__":
    asyncio.run(main())
