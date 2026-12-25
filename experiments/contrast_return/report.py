"""Recompute crossed recovery outcomes from sealed receipts without executing code."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from experiments.contrast_feedback.report import audit_plan, flags, valid
from experiments.contrast_line.design import MODELS, dump, sha
from experiments.contrast_line.report import tail
from experiments.contrast_peer.report import holm

HERE = Path(__file__).resolve().parent
CELLS = ("N0", "N1", "R0", "R1")


def load(s):
    return json.loads((HERE / s).read_bytes())


def design():
    records, _ = audit_plan()
    jobs = []
    for n, r in enumerate(records):
        if r["arms"] and not all(r["arms"]["D"][0]["passed"]):
            jobs.extend([n, a] for a in CELLS)
    random.Random(27014).shuffle(jobs)
    valid(len(jobs) == 200, "count")
    return {
        "jobs": jobs,
        "files": {
            f: sha((HERE / f).read_bytes())
            for f in [
                "report.py",
                "protocol.md",
                "run.py",
                "../contrast_feedback/receipts.json",
                "../contrast_feedback/plan.json",
            ]
        },
    }


def effect(rows, metric, groups):
    diff = defaultdict(list)
    for k, m in sorted(rows):
        v = rows[k, m]
        diff[k].append(
            sum(v[a][metric] for a in groups[:2])
            - sum(v[a][metric] for a in groups[2:])
        )
    units = [sum(d) * (2 // len(d)) for d in diff.values()]
    return {"pp": 25 * sum(units) / len(units), "p": tail(units)}


def report():
    valid(design() == load("plan.json"), "study plan")
    records, audit = audit_plan()
    receipts = load("receipts.json")
    valid(sha(dump(receipts).encode()) == load("seal.json")["collection"], "seal")
    grades = load("grades.json")
    totals = {g: {a: Counter() for a in CELLS} for g in ("all", "invalid", "m3", "q9")}
    seen = set()
    rows = defaultdict(dict)
    billing = Counter()
    for (n, a), x in zip(design()["jobs"], receipts, strict=True):
        k, m, _ = records[n]["job"]
        seed = records[n]["arms"]["D"][0]
        valid(
            x["job"] == [n, a]
            and x["fork"] == seed["digest"]
            and x["role"] == seed["role"]
            and x["reopen"] == a.startswith("R"),
            "fork",
        )
        valid(x["actor"] == ("mind-1" if x["reopen"] else "mind-2"), "branch")
        flags(x["passed"], 2)
        billing["attempts"] += 1
        if x["status"] == "ok":
            valid(
                0 <= x["usd_e9"] <= 1500000
                and 0 < x["tokens"] <= 14000
                and x["model"].lower().startswith(MODELS[m][0])
                and x["provider"].lower() == MODELS[m][1],
                "cost",
            )
            billing.update(
                tokens=x["tokens"], usd_e9=x["usd_e9"], reserved_e9=x["usd_e9"]
            )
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
            billing.update(errors=1, reserved_e9=1500000)
        passed = all(x["passed"])
        hit = False
        if passed:
            h = x["digest"]
            seen.add((k, h))
            g = grades[k][h]
            flags(g["public"], 2)
            flags(g["held"], len(audit[k]))
            hit = (
                g["status"] == ["checked", "checked"]
                and all(g["public"])
                and all(g["held"])
            )
        row = {
            "n": 1,
            "admitted": int(x["validation"] != "invalid" and x["status"] == "ok"),
            "public": int(passed),
            "strict": int(hit),
            "tokens": x.get("tokens", 0),
        }
        rows[k, m][a] = row
        for group in ["all", m] + (
            ["invalid"] if seed["validation"] == "invalid" else []
        ):
            totals[group][a].update(row)
    valid(
        seen == {(k, h) for k, d in grades.items() for h in d}
        and billing["reserved_e9"] <= 300000000,
        "coverage",
    )
    effects = {
        key + "_" + metric: effect(rows, metric, cells)
        for key, cells in (
            ("retain", ["R0", "R1", "N0", "N1"]),
            ("diagnose", ["N1", "R1", "N0", "R0"]),
        )
        for metric in ("admitted", "strict")
    }
    for label, v in holm({key: d["p"] for key, d in effects.items()}).items():
        effects[label]["holm"] = v
    return {
        "totals": totals,
        "exercises": len({k for k, m in rows}),
        "effects": effects,
        "physical": billing,
    }


if __name__ == "__main__":
    print(dump(report()), end="")
