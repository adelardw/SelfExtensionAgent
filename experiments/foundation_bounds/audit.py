"""Cross-check certificates without the split-mask DP used in evaluate.py."""

import json
from collections import defaultdict
from functools import cache
from hashlib import sha256
from pathlib import Path

from . import evaluate as e

ARMS = ("solo", "flat", "adaptive")


def load_projects():
    folder = e.HERE.parent / "project_compare" / "corrected"
    manifest = (folder / "manifest.json").read_bytes()
    trace_id = sha256(manifest).hexdigest()
    rows = json.loads((folder / "report.json").read_text())["verdicts"]
    runs = {}
    for v, entry in zip(rows, json.loads(manifest)["plan"], strict=True):
        k = (v["case"], v["rep"], v["arm"])
        assert k == tuple(entry) and k[1] in (0, 1)
        r = json.loads((folder / "runs" / f"{k[1]}-{k[0]}-{k[2]}.json").read_text())
        u = r["usage"]
        assert k not in runs and k == (r["case"], r["rep"], r["arm"])
        assert trace_id == r["manifest"]
        assert r["sha256"] == v["sha256"] == sha256(r["answer"].encode()).hexdigest()
        assert u["model"] == "qwen/qwen3.5-9b" and u["tokens"] <= 96000
        assert u["cost"] <= 0.014 and len(r["admitted"]) <= 16
        assert set(u["endpoints_used"]) == {"PrimeIntellect"}
        if v["infra"]:
            assert (
                r["problems"] == [["main", "BudgetExceeded", None]]
                and not v["accepted"]
            )
        runs[k] = r, v
    assert len(runs) == 54 and len({k[0] for k in runs}) == 9
    return runs


async def regrade(data: Path):
    from experiments.project_compare.evaluate import grade
    from experiments.project_compare.projects import DATA

    for name, h in DATA.items():
        assert sha256((data / name).read_bytes()).hexdigest() == h
    for r, v in load_projects().values():
        y = await grade(r["case"], r["answer"], data)
        assert (y["ok"], y.get("scores"), y.get("axioms")) == (
            v["accepted"],
            v.get("scores"),
            v.get("axioms"),
        )


def by_information(rows, key):
    cells = defaultdict(list)
    for r in rows:
        cells[key(r)].append(r)

    def best(data):
        return max(range(3), key=lambda a: sum(r["hits"][a] for r in data))

    total = sum(sum(r["hits"][best(cell)] for r in cell) for cell in cells.values())
    held = []
    for rep in (0, 1):
        count = 0
        for cell in cells.values():
            a = best([r for r in cell if r["rep"] != rep])
            count += sum(r["hits"][a] for r in cell if r["rep"] == rep)
        held.append(count)
    return {"in_sample": total, "on_other_repeat": held, "combined": sum(held)}


def projects():
    runs = load_projects()
    table = []
    for case, rep in sorted({k[:2] for k in runs}):
        rr = [runs[case, rep, a] for a in ARMS]
        domains = {r["domain"] for r, v in rr}
        assert len(domains) == 1
        table.append(
            {
                "domain": domains.pop(),
                "case": case,
                "rep": rep,
                "hits": [int(v["accepted"]) for r, v in rr],
                "calls": [len(r["admitted"]) for r, v in rr],
            }
        )
    return {
        "order": ARMS,
        "n": len(table),
        "rows": table,
        "flagged": [list(k) for k, (r, v) in runs.items() if v["infra"]],
        "totals": [sum(t["hits"][a] for t in table) for a in range(3)],
        "union": sum(max(t["hits"]) for t in table),
        "constant": by_information(table, lambda r: "all"),
        "domain": by_information(table, lambda r: r["domain"]),
        "case": by_information(table, lambda r: r["case"]),
    }


def independent_features(s):
    b, w, c = s["bins"], sorted(s["weights"]), s["capacity"]
    return (
        b > 5,
        bool(b & 1),
        c > 25,
        1 in w,
        4 * w[-1] > 3 * c,
        w[b - 1] < 3,
        len(set(w)) >= b,
        w[-2] * 2 > c,
        5 * sum(w[-b:]) > 3 * b * c,
        any(c - v in w[:i] for i, v in enumerate(w)),
    )


def bounds(specs, sheet, tree, fee=1, depth=3):
    data = sheet["times"]
    assert len(data) == len(specs) and e.digest(specs) == sheet["input_sha256"]
    cells = defaultdict(list)
    for s, r in zip(specs, data, strict=True):
        obs = independent_features(s)
        assert obs == e.observe(s)
        cells[obs].append(r)
    bucket = tuple(sorted(cells))

    @cache
    def counts(row, spent):
        return tuple(sum(r[a] + spent <= 128 for r in cells[row]) for a in range(4))

    @cache
    def fixed(ix, spent):
        return max(map(sum, zip(*(counts(x, spent) for x in ix)))) if ix else 0

    def split(ix, q):
        return tuple(x for x in ix if not x[q]), tuple(x for x in ix if x[q])

    @cache
    def best(ix, remaining, price, spent):
        # This version even allows repeated and constant questions.
        scores = [fixed(ix, spent)]
        if remaining:
            for q in range(10):
                scores.append(
                    sum(
                        best(child, remaining - 1, price, spent + price)
                        for child in split(ix, q)
                    )
                )
        return max(scores)

    charges = []

    def walk(ix, node, remaining, spent, path=""):
        v = best(ix, remaining, fee, spent)
        if isinstance(node, int):
            got = sum(counts(x, spent)[node] for x in ix)
            charges.append([path, "action", node, v - got])
            return got
        q, l, r = node
        assert remaining > 0 and q in range(10)
        subs = split(ix, q)
        next_v = sum(best(z, remaining - 1, fee, spent + fee) for z in subs)
        charges.append([path, "question", q, v - next_v])
        return sum(
            walk(z, t, remaining - 1, spent + fee, path + str(i))
            for i, (z, t) in enumerate(zip(subs, (l, r), strict=True))
        )

    u = sum(any(t <= 128 for t in row) for row in data)
    i = sum(max(counts(x, 0)) for x in bucket)
    f = best(bucket, depth, 0, 0)
    v = best(bucket, depth, fee, 0)
    got = walk(bucket, tree, depth, 0)
    ref = sheet["comparisons"][str(fee)]
    assert (
        v == ref["hindsight"]["adaptive"] and got == ref["fitted"]["adaptive"]["solved"]
    )
    assert f == sheet["comparisons"]["0"]["hindsight"]["adaptive"]
    assert u >= i >= f >= v >= got and u == sheet["union"]
    assert min(cost for *_, cost in charges) >= 0
    assert v - got == sum(cost for *_, cost in charges)
    return {
        "cells": len(bucket),
        "union": u,
        "observations": i,
        "free_tree": f,
        "paid_tree": v,
        "deployed": got,
        "gaps": [u - i, i - f, f - v, v - got],
        "local_losses": charges,
    }


def audit(result):
    train = list(e.solver.fresh())
    out = {"qwen": projects()}
    for name, specs in [("train", train), *e.generate(train)]:
        sheet = result[name]
        out[name] = {
            str(fee): bounds(
                specs, sheet, result["policies"][str(fee)]["adaptive"][2], fee
            )
            for fee in e.PRICE
        }
    return out


if __name__ == "__main__":
    e.check_inputs()
    report = audit(json.loads((e.HERE / "search.json").read_text()))
    (e.HERE / "audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print({k: v for k, v in report["qwen"].items() if k != "rows"})
    for split in ("test", "shift"):
        print(split, report[split]["1"])
