"""Recheck saved candidates in isolation without sending any model requests."""

import asyncio
import json
from collections import Counter
from itertools import product
from unittest.mock import patch

from experiments.collective_runtime.audit import undo

from . import trial as tr
from .caller import study
from .projects import CASES


def additional():
    """Post hoc stress grid. Never supply these inputs to a candidate author."""
    return {
        "add": list(
            product(
                [
                    "",
                    "a=old&a=end&b=",
                    "k=%2B&k=x&z=2",
                    "k=1&a=y&k=2",
                    "a+b=space&%26=1",
                ],
                ["a", "k", "&", "a b"],
                [True, False, None, 4.5, 0, "a b", "ç", "+"],
            )
        ),
        "query": list(
            product(
                [
                    "/a?f=2&f=1#anchor",
                    "?a&b=&a=yes",
                    "/?a=+&f=%2B",
                    "/x?b=1&a=b&b=2",
                    "/x?q=1&z=1#end",
                ],
                [
                    {k: v, "new": "é &+"}
                    for k in ("a", "f", "b", "a b")
                    for v in (None, True, 0, "", "a b", "+", "&", "/")
                ],
            )
        ),
    }


async def replay(k, row):
    t = CASES[k]
    code = row["code"]
    with patch.multiple(
        tr.run, TASKS={t.package: t.task()}, reference=lambda _: t.reference
    ):
        p = tr.run.project(t.package)
        if not code:
            assert not (row["public"] or row["hidden"] or row["checked"])
            return "no_code", None
        a = await tr.run.grade(p, code)
        b = await tr.run.grade(p, code, True)
        assert [a["ok"], b["ok"]] == [row["public"], row["hidden"]], k
        if not a["ok"]:
            return next(
                (
                    e
                    for e in (
                        "RecursionError",
                        "AttributeError",
                        "TypeError",
                        "NameError",
                        "ImportError",
                        "Failed example",
                    )
                    if e in a["output"]
                ),
                "other",
            ), None
        if not b["ok"]:
            return "public_only", None
        grid = additional()[k]
        assert all(x not in (*t.public, *t.inputs(), *t.held) for x in grid)
        correct = 0
        for i in range(0, len(grid), 10):
            batch = grid[i : i + 10]
            values = await tr.run.observe(p, code, batch)
            correct += sum(
                observed == t.reference(*args)
                for args, observed in zip(batch, values, strict=True)
            )
        return "public_and_held", {"ok": correct, "total": len(grid)}


def verify_versions():
    tr.require_integrity()
    for path, stage, plan in [
        (tr.OUT, "caller", tr.manifest()),
        (study.ROOT, "abstain", study.manifest()),
    ]:
        plan["files"] = tr.run.fingerprint(
            undo(tr.source_hashes(), "context_value/" + stage)
        )
        assert json.loads(json.dumps(plan)) == study.read(path / "manifest.json")
    resume = study.read(study.ROOT.parent / "resume.json")
    assert resume["runtime"] == tr.run.fingerprint(
        undo(tr.source_hashes(), "context_value/types")
    )
    for name, digest in resume["completed"].items():
        assert tr.run.fingerprint((study.ROOT / name).read_text()) == digest


async def series(path, arms):
    first = path == tr.OUT
    draws = {}
    opportunities = []
    wins = {a: [] for a in arms}
    mistakes = Counter()
    extra = {}
    within = Counter()
    outcomes = {}
    for k, m, r, order in study.read(path / "manifest.json")["jobs"]:
        key = f"{k}-{m}-{r}"
        record = study.read(path / (key + ".json"))
        assert record["key"] == key and set(record["outcomes"]) == set(arms)
        offered = record["offered"]
        if offered:
            opportunities.append(key)
        prefix = study.read(tr.OUT / (key + "-prefix.json"))
        names = order if not first or offered else order[:1]
        if first:
            names = [*names, "prefix"]
        for name in names:
            stem = f"{key}-{name}"
            row = study.read(path / (stem + ".json"))
            assert not row["sent"] or (offered and name in ("input", "answer", "peer"))
            assert row["sent"] == (offered and name in ("input", "answer", "peer"))
            result, stress = await replay(k, row)
            if stress:
                extra[stem] = stress
            mistakes[result] += 1
            draws[stem] = row
        for arm, o in record["outcomes"].items():
            actual = (
                arm
                if offered
                else (order[0] if first else "caller" if arm == "peer" else arm)
            )
            final = draws[f"{key}-{actual}"]
            for field in ("tokens", "cost", "calls", "seconds"):
                assert abs(prefix[field] + final[field] - o[field]) < 0.00051
            valid = (
                o["calls"] <= 2
                and o["tokens"] <= 24000
                and o["cost"] <= 0.005
                and o["seconds"] <= 100
            )
            assert valid == o["within"]
            assert o["success"] == (
                valid and final["checked"] and final["public"] and final["hidden"]
            )
            if o["success"]:
                wins[arm].append(key)
            within[arm] += valid
        outcomes[key] = record["outcomes"]
    assert {p.stem for p in path.glob("*-?-?-*.json")} == set(draws)
    return {
        "blocks": len(outcomes),
        "offers": opportunities,
        "successes": wins,
        "within": within,
        "sent": sum(x["sent"] for x in draws.values()),
        "extra": extra,
        "replay": mistakes,
        "tokens": sum(x["tokens"] for x in draws.values()),
        "calls": sum(x["calls"] for x in draws.values()),
        "truncations": sum(x["truncations"] for x in draws.values()),
        "errors": sum(bool(x["problems"]) for x in draws.values()),
        "billed_usd": round(sum(x["cost"] for x in draws.values()), 9),
        "mean_tokens": {
            a: round(sum(o[a]["tokens"] for o in outcomes.values()) / len(outcomes), 1)
            for a in arms
        },
        "success_when_offered": {
            a: len(set(keys) & set(opportunities)) for a, keys in wins.items()
        },
    }


async def main():
    verify_versions()
    tr.hitl.set_work_mode("auto")
    result = {
        "message": await series(tr.OUT, tr.ARMS),
        "search": await series(study.ROOT, study.ARMS),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
