"""Run public checks on archived drafts, then independently grade frozen decisions."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from experiments.swarm_loops.analyze import audit_cell, fingerprint, read, summary
from experiments.swarm_loops.replay import confirm
from experiments.swarm_loops.run import (
    NEW,
    ROOT,
    SUITE,
    check,
    digest,
    freeze,
    messages,
)

from .controller import SingleSlot

OUT = Path(__file__).parent
ARMS = {"first": (1, False), "serial": (4, False), "interleave": (4, True)}
CAPS = {"two": (2, False), "three": (3, False)}


def key(source):
    return digest(source.encode()) if source else None


async def select(case, task, arm, proposals):
    used = []

    async def verify(label, source):
        return await check(task, label, source)

    async def propose(request):
        name = f"{case}-{request.role}"
        row = proposals[name]
        if row["prompt"] != fingerprint(messages(task, request)):
            raise ValueError(f"{name} has a different prompt")
        usage = row["usage"]
        if (
            usage["model"] != "qwen/qwen3.5-9b"
            or usage["calls"] != 1
            or usage["tokens"] > 9000
            or usage["cost"] > 0.0015
        ):
            raise ValueError("Unexpected provider record")
        used.append(name)
        return row["source"]

    calls, early = (ARMS | CAPS)[arm]
    engine = SingleSlot(task.tests, verify, propose, calls=calls, compose_early=early)
    answer = await engine.run()
    if engine.invalid:
        raise RuntimeError("Indeterminate verifier")
    return {
        "case": case,
        "arm": arm,
        "used": used,
        "checks": engine.spent,
        "events": engine.events,
        "invalid": engine.invalid,
        "source": answer,
    }


async def grade(cells, proposals, arms, prefix):
    from experiments.component_search.hidden import TESTS
    from experiments.swarm_loops.private import EXTRA

    rows = summary()["rows"]
    checked = {}
    report = {}
    for cell in cells:
        case, arm, source = cell["case"], cell["arm"], cell["source"]
        h = key(source)
        if source and (case, h) not in checked:
            ok = await check(SUITE[case], None, source, {**EXTRA, **TESTS}[case])
            if type(ok) is not bool:
                raise RuntimeError("Indeterminate holdout")
            checked[case, h] = ok
        stats = audit_cell(cell, checked.get((case, h), False), proposals)
        ref = read(ROOT / "selection" / f"{case}-pool.json")
        stats["same_as_pool"] = int(source == ref["source"])
        if stats["same_as_pool"] and stats["strict"] != rows[f"{case}-pool"]["strict"]:
            raise ValueError("Grade changed")
        rows[f"{case}-{arm}"] = stats
        report[f"{case}-{arm}"] = dict(stats, selected=h)
    result = {}
    for split, cases in (
        ("all", SUITE),
        ("fresh", NEW),
        ("development", set(SUITE) - set(NEW)),
    ):
        result[split] = {}
        for arm in ("solo", "flat", "pool", *arms):
            total = Counter()
            for c in sorted(cases):
                total.update(rows[f"{c}-{arm}"])
            total["usd"] = round(total["usd"], 8)
            result[split][arm] = dict(total)
            print(
                split,
                arm,
                *(
                    total[k]
                    for k in (
                        "calls",
                        "tokens",
                        "checks",
                        "public",
                        "strict",
                        "same_as_pool",
                    )
                ),
            )
    freeze(OUT / (prefix + "report.json"), {"totals": result, "rows": report})


async def main(caps=False):
    confirm()
    arms, prefix = (CAPS, "caps-") if caps else (ARMS, "")
    proposals = {p.stem: read(p) for p in (ROOT / "calls").glob("*.json")}
    cells = []
    for case, task in SUITE.items():
        for arm in arms:
            cells.append(await select(case, task, arm, proposals))
    # Keep digests and event provenance, never duplicate model source on disk.
    freeze(
        OUT / (prefix + "selections.json"),
        [dict(c, source=key(c["source"])) for c in cells],
    )
    await grade(cells, proposals, arms, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caps", action="store_true", help="Additional two- and three-call ablations"
    )
    asyncio.run(main(parser.parse_args().caps))
