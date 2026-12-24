"""Offline evaluation of the intervention at a failed first program, stdlib only."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from experiments.contrast_repair.report import read, require, sha, stats
else:
    sys.path.insert(0, str(HERE.parents[1]))
    from experiments.contrast_repair.report import read, require, sha, stats

ARMS = ("fresh", "static", "routed", "retain")


def holm(p):
    ordered = sorted(p, key=p.get)
    running = 0.0
    out = {}
    for i, k in enumerate(ordered):
        running = max(running, min(1.0, p[k] * (len(p) - i)))
        out[k] = running
    return out


def family(k):
    return k.split("_")[0]


def valid(r, n):
    require(
        len(r["passed"]) == n > 0 and all(type(v) is bool for v in r["passed"]),
        "bad panel",
    )
    return r["status"] == "checked" and all(r["passed"])


def report():
    plan = read(HERE / "plan.json")
    data = read(HERE / "public.json")
    ctrl = read(HERE / "control.json")
    grades = read(HERE / "grades.json")
    seal = read(HERE / "seal.json")
    require(
        set(data)
        == {k for k, v in ctrl.items() if v == ["ok", "ok", "checked", "checked"]},
        "controls",
    )
    require(
        len(ctrl) == 282
        and len(plan["order"]) == len(data) == 273
        and set(plan["order"]) == set(data),
        "design",
    )
    require(set(plan["models"]) == {"m3", "q9"}, "models")
    earlier = {
        k
        for sub in ("", "replication", "prospective")
        for k, _ in read(HERE.parent / "contrast" / sub / "plan.json")["jobs"]
    }
    require(not earlier.intersection(ctrl), "duplicate cohort")
    for path, digest in plan["files"].items():
        require(sha((HERE.parent / path).read_bytes()) == digest, path)
    used = set()
    seen = set()

    def load(name):
        p = HERE / name
        require(sha(p.read_bytes()) == seal[name], name)
        used.add(name)
        return read(p)

    rows = {}
    physical = Counter()
    for k in plan["order"]:
        d = data[k]
        for m, (model, provider) in plan["models"].items():
            b = load(f"blocks/{k}-{m}.json")
            gate = load(f"blocks/{k}-{m}.gate")
            require(
                b["gate"] == gate and (k, m) == (gate["task"], gate["model"]), "gate"
            )
            first = gate["seed"]
            arms = gate["requests"]
            n = len(d["tests"])
            require(
                not arms
                or (
                    gate["status"] == "checked"
                    and not all(gate["passed"])
                    and set(arms) == set(ARMS)
                ),
                "trigger",
            )
            require(
                set(arms.values()) == set(b["results"]) and first not in arms.values(),
                "second request",
            )
            distinct = list(dict.fromkeys(arms[a] for a in ARMS)) if arms else []
            random.Random("H5/" + k + m).shuffle(distinct)
            require(distinct == gate["order"], "order")
            calls = {}
            for key, record in {first: gate, **b["results"]}.items():
                name = f"{k}-{m}-{key}"
                call = load("calls/" + name + ".json")
                require(
                    (k, m, key) == (call["task"], call["model"], call["request"]),
                    "identity",
                )
                u = call["usage"]
                cost = round(u["usd"] * 1e9)
                require(0 <= u["tokens"] <= 7500 and 0 <= cost <= 1500000, "cap")
                physical["slots"] += 1
                physical["requests"] += int("ms" in u)
                physical["tokens"] += u["tokens"]
                physical["usd_e9"] += cost
                physical["accounted_e9"] += cost if u["status"] == "ok" else 1500000
                physical[u["status"]] += 1
                if u["status"] == "ok":
                    require(
                        u["model"].startswith(model)
                        and u["provider"].lower() == provider
                        and u["output"] <= 900,
                        "endpoint",
                    )
                else:
                    require(not call["source"], "unaccounted source")
                live = valid(record, n)
                hit = False
                if live:
                    seen.add(name)
                    audit = grades[name]
                    require(
                        audit["total"] == d["held"] > 0
                        and 0 <= audit["passed"] <= d["held"],
                        "hidden coverage",
                    )
                    hit = (
                        audit["status"] == "checked"
                        and audit["total"] == audit["passed"]
                    )
                calls[key] = {
                    "live": int(live),
                    "strict": int(hit),
                    "tokens": u["tokens"],
                    "usd_e9": cost,
                    "error": int(u["status"] != "ok"),
                }
            seed = calls[first]
            for a in ARMS:
                last = calls[arms.get(a, first)]
                row = {
                    "n": 1,
                    "eligible": int(bool(arms)),
                    "changed": int(bool(arms) and arms["routed"] != arms["static"]),
                    "first": seed["strict"],
                    "first_live": seed["live"],
                    "strict": last["strict"],
                    "live": last["live"],
                    "rescued": last["strict"] - seed["strict"],
                    "false": last["live"] - last["strict"],
                    "abstain": 1 - last["live"],
                    "slots": 1 + int(bool(arms)),
                }
                for f in ("tokens", "usd_e9", "error"):
                    row[f] = seed[f] + int(bool(arms)) * last[f]
                require(
                    row["rescued"] >= 0 and row["rescued"] <= row["eligible"],
                    "non-shared stop",
                )
                rows[k, m, a] = row
    require(
        used == set(seal)
        and seen == set(grades)
        and physical["accounted_e9"] <= plan["cap"],
        "incomplete",
    )
    require(
        used
        == {
            p.relative_to(HERE).as_posix()
            for folder in ("blocks", "calls")
            for p in (HERE / folder).iterdir()
        },
        "extra outcomes",
    )
    summary = {}
    groups = (
        "all",
        "m3",
        "q9",
        "HumanEval",
        "Mbpp",
        "HumanEval-q9",
        "Mbpp-q9",
        "HumanEval-m3",
        "Mbpp-m3",
        "changed",
    )
    for label in groups:
        summary[label] = {}
        for a in ARMS:
            records = [
                r
                for (k, m, t), r in rows.items()
                if t == a
                and (
                    label in ("all", m, family(k), family(k) + "-" + m)
                    or (label == "changed" and r["changed"])
                )
            ]
            summary[label][a] = dict(sum(map(Counter, records), Counter()))
    comps = {}
    for other in ("static", "fresh", "retain"):
        blocks = [
            (family(k), k, r["strict"] - rows[k, m, other]["strict"])
            for (k, m, a), r in rows.items()
            if a == "routed"
        ]
        st = stats(blocks, 603851)
        st["eligible_pp"] = round(
            100
            * (st["cell_wins"] - st["cell_losses"])
            / summary["all"]["routed"]["eligible"],
            6,
        )
        for m in plan["models"]:
            st[m] = stats(
                [
                    (family(k), k, r["strict"] - rows[k, u, other]["strict"])
                    for (k, u, t), r in rows.items()
                    if t == "routed" and u == m
                ],
                None,
            )
        comps[other] = st
    for k, p in holm({k: r["p"] for k, r in comps.items()}).items():
        comps[k]["holm"] = p
    return {"physical": dict(physical), "summary": summary, "comparisons": comps}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
