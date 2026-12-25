"""Recompute using hashes and test receipts. Never execute candidates here."""

import json
import random
from collections import Counter

from experiments.contrast_line.report import paired

from .design import HERE, MODELS, ROLES, dump, sha


def read(name):
    return json.loads((HERE / name).read_bytes())


def valid(ok, label):
    if not ok:
        raise ValueError(label)


def flags(values, n):
    valid(len(values) == n and all(type(x) is bool for x in values), "invalid verdict")


def audit_plan():
    plan = read("plan.json")
    for p, h in plan["files"].items():
        valid(sha((HERE / p).read_bytes()) == h, p)
    for name in ("public", "audit"):
        valid(sha((HERE / (name + ".json")).read_bytes()) == plan[name], name)
    public, audit = read("public.json"), read("audit.json")
    valid(
        set(public) == set(audit)
        and len(public) == plan["exercises"] == 49
        and sum(map(len, audit.values())) == plan["held"] == 238,
        "release",
    )
    valid(not set(public).intersection(read("../contrast_fork/public.json")), "overlap")
    jobs = [[k, m, None] for k in sorted(public) for m in sorted(MODELS)]
    rng = random.Random(310722)
    for job in jobs:
        job[2] = rng.sample("ABD", 3)
    rng.shuffle(jobs)
    valid(plan["jobs"] == jobs, "order")
    receipts = read("receipts.json")
    valid(
        sha(dump(receipts).encode()) == read("seal.json")["collection"],
        "collection changed",
    )
    valid([r["job"] for r in receipts] == jobs, "missing assignments")
    return receipts, audit


def path(seed, arms, a):
    rows = [seed, *arms.get("B" if a == "C" else a, [])]
    if a == "C" and len(rows) == 3 and all(rows[1]["passed"]):
        return rows[:2]
    return rows


def report():
    receipts, audit = audit_plan()
    grades = read("grades.json")
    totals = {m: {a: Counter() for a in "ABCD"} for m in ("all", *MODELS)}
    used = set()
    obs = {}
    billing = Counter()
    for r in receipts:
        k, m, _ = r["job"]
        seed = r["seed"]
        arms = r["arms"]
        rejected = not all(seed["passed"])
        valid(
            set(arms) == (set("ABD") if rejected else set())
            and seed["actor"] == "main"
            and seed["role"] is None,
            "branch point",
        )
        for a, panel in arms.items():
            valid(
                len(panel) == (1 if a != "B" and all(panel[0]["passed"]) else 2), "stop"
            )
            for j, x in enumerate(panel):
                reopen = (
                    a == "D"
                    and j == 1
                    and sum(panel[0]["passed"]) > sum(seed["passed"])
                )
                actor = (
                    "main" if a == "A" else "mind-1" if j == 0 or reopen else "mind-2"
                )
                valid(x["actor"] == actor and x["reopen"] == reopen, "identity")
                valid(
                    x["role"] in range(len(ROLES))
                    and (a != "A" or x["role"] == 0)
                    and (a != "B" or x["role"] == j),
                    "role",
                )
                if a == "D" and j:
                    valid((x["role"] == panel[0]["role"]) == reopen, "reuse")
        for x in [seed, *(x for p in arms.values() for x in p)]:
            flags(x["passed"], 2)
            billing["attempts"] += 1
            if x["status"] == "ok":
                valid(
                    0 <= x["usd_e9"] <= 1500000
                    and 0 < x["tokens"] <= 14000
                    and x["model"].lower().startswith(MODELS[m][0])
                    and x["provider"].lower() == MODELS[m][1],
                    "meter",
                )
                billing["tokens"] += x["tokens"]
                billing["usd_e9"] += x["usd_e9"]
                billing["reserved_e9"] += x["usd_e9"]
            else:
                valid(
                    x["status"]
                    in {
                        "transport",
                        "http408",
                        "http429",
                        "http500",
                        "http502",
                        "http503",
                        "http504",
                    }
                    and not any(x["passed"]),
                    "uncertain",
                )
                billing["errors"] += 1
                billing["reserved_e9"] += 1500000
        for a in "ABCD":
            rows = path(seed, arms, a)
            winner = max(rows, key=lambda x: sum(x["passed"]))
            passed = all(winner["passed"])
            hit = False
            if passed:
                digest = winner["digest"]
                used.add((k, digest))
                grade = grades[k][digest]
                flags(grade["public"], 2)
                flags(grade["held"], len(audit[k]))
                hit = (
                    all(grade["public"])
                    and all(grade["held"])
                    and grade["status"] == ["checked", "checked"]
                )
            v = {
                "hit": int(hit),
                "public": int(passed),
                "false_public": int(passed and not hit),
                "repair_opportunities": int(rejected),
                "repairs": int(rejected and hit),
                "seed_public": int(not rejected),
                "tokens": sum(x.get("tokens", 0) for x in rows),
                "calls": len(rows),
                "reopened": sum(x["reopen"] for x in rows),
                "reopened_hit": int(hit and any(x["reopen"] for x in rows)),
            }
            for group in (m, "all"):
                totals[group][a].update(v)
            obs[k, m, a] = v
        valid(obs[k, m, "B"]["hit"] == obs[k, m, "C"]["hit"], "prefix")
    valid(billing["reserved_e9"] <= 390000000, "cap")
    valid(used == {(k, h) for k, d in grades.items() for h in d}, "grades")
    primary = paired(obs, "C")
    secondary = paired(obs, "A")
    for pair in (primary, secondary):
        del pair["repository_net_hits"], pair["repository_p"]
    return {
        "totals": totals,
        "physical": billing,
        "primary": primary,
        "secondary": secondary,
        "promising": primary["p"] < 0.05
        and min(primary["by_endpoint_pp"].values()) > 0
        and secondary["pp"] > 0,
    }


if __name__ == "__main__":
    print(dump(report()), end="")
