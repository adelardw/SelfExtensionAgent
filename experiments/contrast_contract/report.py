"""Standard-library paired analysis. The old audit panel stays out of inference."""

import json
import random
from collections import Counter
from pathlib import Path

from experiments.contrast_feedback.report import flags, valid
from experiments.contrast_line.design import MODELS, dump, sha
from experiments.contrast_line.report import paired

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE / p).read_bytes())


def design():
    old = read("../contrast_fork/public.json")
    keys = sorted(k for k in old if "cipher" not in k and "crypto" not in k)
    valid(
        len(keys) == 68
        and not set(keys).intersection(read("../contrast_feedback/public.json")),
        "tasks",
    )
    jobs = [[k, m, a] for k in keys for m in sorted(MODELS) for a in "AB"]
    random.Random(912456).shuffle(jobs)
    return {
        "files": {
            f: sha((HERE / f).read_bytes())
            for f in (
                "run.py",
                "report.py",
                "protocol.md",
                "../contrast_fork/public.json",
                "../contrast_fork/audit.json",
                "../contrast_feedback/run.py",
                "../contrast_repair/dataset.py",
                "../contrast_line/report.py",
            )
        },
        "jobs": jobs,
    }


def report():
    p = design()
    valid(p == read("plan.json"), "plan")
    records = read("receipts.json")
    grades = read("grades.json")
    valid(sha(dump(records).encode()) == read("seal.json")["collection"], "seal")
    public = read("../contrast_fork/public.json")
    audit = read("../contrast_fork/audit.json")
    totals = {g: {a: Counter() for a in "AB"} for g in ("all", *MODELS)}
    debit = 0
    data = {}
    used = set()
    for (k, m, a), x in zip(p["jobs"], records, strict=True):
        valid(
            x["job"] == [k, m, a] and x["actor"] == "main" and x["role"] is None,
            "branch",
        )
        flags(x["passed"], 2)
        ok = x["status"] == "ok"
        if ok:
            valid(
                0 <= x["usd_e9"] <= 1500000
                and 0 < x["tokens"] <= 14000
                and x["model"].lower().startswith(MODELS[m][0])
                and x["provider"].lower() == MODELS[m][1],
                "cost",
            )
            debit += x["usd_e9"]
        else:
            valid(
                not any(x["passed"])
                and x["status"]
                in {
                    "transport",
                    "http408",
                    "http429",
                    "http500",
                    "http502",
                    "http503",
                    "http504",
                },
                "transport",
            )
            debit += 1500000
        passed = all(x["passed"])
        hit = False
        if passed:
            h = x["digest"]
            used.add((k, h))
            g = grades[k][h]
            flags(g["public"], len(public[k]["tests"]))
            flags(g["held"], len(audit[k]))
            hit = (
                g["status"] == ["checked", "checked"]
                and all(g["public"])
                and all(g["held"])
            )
        row = {
            "n": 1,
            "admitted": int(ok and x["validation"] != "invalid"),
            "public": int(passed),
            "strict": int(hit),
            "errors": int(not ok),
            "tokens": x.get("tokens", 0),
            "usd_e9": x.get("usd_e9", 0),
        }
        data[k, m, "D" if a == "B" else "A"] = row
        for g in ("all", m):
            totals[g][a].update(row)
    valid(
        debit <= 390000000 and used == {(k, h) for k, v in grades.items() for h in v},
        "coverage",
    )
    effects = {}
    for metric in ("admitted", "strict"):
        e = paired({k: {"hit": v[metric]} for k, v in data.items()}, "A")
        del e["repository_net_hits"], e["repository_p"]
        effects[metric] = e
    primary = effects["admitted"]
    return {
        "totals": totals,
        "effects": effects,
        "debit": debit,
        "criterion": primary["p"] < 0.05
        and min(primary["by_endpoint_pp"].values()) > 0,
    }


if __name__ == "__main__":
    print(dump(report()), end="")
