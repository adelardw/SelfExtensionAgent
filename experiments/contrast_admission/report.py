"""Reproduce the admission trial from task-blocked receipts without executing solutions."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_peer.report import family, holm
from experiments.contrast_repair import report as d

ARMS = ("single", "masked", "deferred", "relay")
E = HERE.parent / "contrast_peer"


def paired(blocks, seed=268991):
    """Group by problem within corpus. Some problems have only one eligible endpoint."""
    out = d.stats(blocks, None)
    by = defaultdict(Counter)
    weights = Counter()
    for corpus, task, diff in blocks:
        by[corpus][task] += diff
        weights[corpus, task] += 1
    groups = [
        [(v, weights[c, k]) for k, v in sorted(x.items())]
        for c, x in sorted(by.items())
    ]
    rng = random.Random(seed)
    draws = []
    for _ in range(10000):
        delta = n = 0
        for g in groups:
            for v, w in rng.choices(g, k=len(g)):
                delta += v
                n += w
        draws.append(100 * delta / n)
    draws.sort()
    out["ci"] = [round(draws[j], 6) for j in (249, 9749)]
    return out


def decisions(row, arm):
    quotes = [q for q in row["quotes"] if q["stage"] == "wave"]
    changed = 0
    feasible = 0
    for i, q in enumerate(quotes):
        s = q["scores"]
        rec = q["recommended"]
        d.require(rec in s and s[rec] == max(s.values()), "quote")
        can = i == 0 and rec in {"repair", "independent"} and s.get("pair", 0) > 0
        feasible += int(can)
        override = can and arm in {"deferred", "relay"}
        d.require(q["selected"] == ("pair" if override else rec), "treatment")
        changed += int(override)
    return {
        "quoted": int(bool(quotes)),
        "eligible": feasible,
        "override": changed,
        "initial_pair": int(bool(quotes) and quotes[0]["recommended"] == "pair"),
        "selected_pair": sum(q["selected"] == "pair" for q in quotes),
        "saved": row["events"].get("peer-saved", 0),
    }


def lineage(row, grades, strict):
    """Descriptive linkage from an observed sibling edge to a preview and the final file.

    A digest match establishes identity of text. It cannot attribute the proposal
    to the message. Multiple messages in one assignment count only once.
    """
    receivers = set()
    seen = set()
    for packet in row["packets"]:
        for kind, donor, _ in packet["edges"]:
            if kind == "peer_evidence":
                d.require(donor in seen and donor != packet["actor"], "missing donor")
                receivers.add(packet["actor"])
        seen.add(packet["actor"])
    proposed = {
        p["digest"]
        for p in row["probes"]
        if p["actor"] in receivers and p["kind"] == "preview"
    }
    public = {
        h
        for h in proposed
        if grades[h]["status"][0] == "checked" and all(grades[h]["public"])
    }
    accepted = {
        h
        for h in public
        if grades[h]["status"][1] == "checked" and d.held_ok(grades[h])
    }
    return {
        "receipt": int(bool(receivers)),
        "preview": int(bool(proposed)),
        "preview_public": int(bool(public)),
        "preview_strict": int(bool(accepted)),
        "delivered_preview": int(bool(strict) and row["final"] in accepted),
        "delivered_after_edge": int(bool(strict) and bool(receivers)),
    }


def rows():
    p = d.read(HERE / "plan.json")
    for name, digest in p["files"].items():
        d.require(d.sha((HERE.parent / name).read_bytes()) == digest, name)
    seal = d.read(HERE / "seal.json")
    public = d.read(E / "public.json")
    grades = d.read(HERE / "grades.json")
    inputs = {}
    for k, item in public.items():
        for m in d.MODELS:
            id = f"{k}-{m}"
            gate = d.read(E / "blocks" / (id + ".gate"))
            if not gate["requests"]:
                continue
            draft = d.read(E / "calls" / (id + "-" + gate["seed"] + ".json"))
            v = dict(**item, seeds={m: draft["source"]}, passed={m: gate["passed"]})
            d.require(d.fingerprint(v) == p["data"][id], "matched state")
            inputs[k, m] = v
    expected = {(k, m, a) for k, m in inputs for a in ARMS}
    d.require(len(inputs) == len(p["data"]) == 143 and len(grades) == 105, "cohort")
    d.require(
        len(p["jobs"]) == len(seal) == len(expected)
        and set(map(tuple, p["jobs"])) == expected,
        "blocks",
    )
    d.require(set(seal) == {f.stem for f in (HERE / "runs").glob("*.json")}, "runs")
    tasks = defaultdict(set)
    sources = defaultdict(set)
    out = {}
    for k, m, a in p["jobs"]:
        key = f"{k}-{m}-{a}"
        path = HERE / "runs" / (key + ".json")
        d.require(d.sha(path.read_bytes()) == seal[key], key)
        row = d.read(path)
        v = inputs[k, m]
        d.require(
            row["job"] == [k, m, a] and row["seed"] == d.fingerprint(v["seeds"][m]),
            "seed",
        )
        tasks[k, m].add(row["task"])
        r = d.measures(row, k, m, a, v, p["config"], grades, sources)
        r["packed_requests"] = len(row["packets"])
        r.update(decisions(row, a))
        r.update(lineage(row, grades[k], r["strict"]))
        r["reserve_e9"] = (
            5000000 if r["estimated"] or r["requests"] != r["calls"] else r["usd_e9"]
        )
        r["rate_limits"] = sum(e[-1] == 429 for e in row["problems"])
        out[k, m, a] = r
    d.require(all(len(v) == 1 for v in tasks.values()), "unmatched prompts")
    d.require(
        set(grades) == set(sources)
        and all(set(grades[k]) == ids for k, ids in sources.items()),
        "missing grade",
    )
    d.require(sum(r["reserve_e9"] for r in out.values()) <= p["cap"], "trial cap")
    return out


def joint_policy(data):
    """Project the conditional repair contrast onto every E first call, including abstentions."""
    grades = d.read(E / "grades.json")
    totals = Counter()
    diffs = []
    for task in d.read(E / "public.json"):
        for m in d.MODELS:
            id = f"{task}-{m}"
            gate = d.read(E / "blocks" / (id + ".gate"))
            opened = bool(gate["requests"])
            d.require(opened == ((task, m, "single") in data), "gate")
            if opened:
                left = data[task, m, "single"]["strict"]
                right = data[task, m, "relay"]["strict"]
            else:
                passed = gate["status"] == "checked" and all(gate["passed"])
                verdict = grades.get(id + "-" + gate["seed"])
                d.require(passed == (verdict is not None), "held decision")
                hit = (
                    passed
                    and verdict["status"] == "checked"
                    and verdict["total"] == verdict["passed"]
                )
                totals["unchanged_hits"] += int(hit)
                left = right = int(hit)
            totals["single"] += left
            totals["relay"] += right
            diffs.append((family(task), task, right - left))
    return {"totals": dict(totals), "contrast": paired(diffs)}


def exploratory(data, cells):
    """Report all pairs, including the unplanned full comparison, without selecting a stratum."""
    tests = {}
    for i, a in enumerate(ARMS):
        for b in ARMS[:i]:
            for group in ("all", "m3", "q9", "HumanEval", "Mbpp"):
                blocks = [
                    (family(k), k, data[k, m, a]["strict"] - data[k, m, b]["strict"])
                    for k, m in cells
                    if group in ("all", m, family(k))
                ]
                tests[f"{a}-{b}/{group}"] = paired(blocks)
    for key, p in holm({key: t["p"] for key, t in tests.items()}).items():
        tests[key]["holm_30"] = p
    # Hold the triggered cohort fixed. No receipt is used as an inclusion criterion.
    flow = {}
    for other in ("deferred", "single"):
        counts = Counter()
        for k, m in cells:
            r = data[k, m, "relay"]
            t = data[k, m, other]
            outcome = (
                "win"
                if r["strict"] > t["strict"]
                else "loss"
                if r["strict"] < t["strict"]
                else "tie"
            )
            counts[outcome] += 1
            if r["receipt"]:
                counts[outcome + "_receipt"] += 1
            if r["delivered_preview"]:
                counts[outcome + "_exact"] += 1
        flow[other] = dict(counts)
    return {"all_pairs": tests, "trace_linkage": flow}


def report():
    data = rows()
    cells = sorted({(k, m) for k, m, a in data})
    summary = {}
    for group in (
        "all",
        "m3",
        "q9",
        "HumanEval",
        "Mbpp",
        "HumanEval-m3",
        "HumanEval-q9",
        "Mbpp-m3",
        "Mbpp-q9",
    ):
        current = [
            (k, m)
            for k, m in cells
            if group in ("all", m, family(k), family(k) + "-" + m)
        ]
        summary[group] = {
            a: d.describe([data[k, m, a] for k, m in current]) for a in ARMS
        }
    comparisons = {}
    for a, b in zip(ARMS[1:], ARMS[:-1], strict=True):
        blocks = [
            (family(k), k, data[k, m, a]["strict"] - data[k, m, b]["strict"])
            for k, m in cells
        ]
        test = paired(blocks)
        test["by_group"] = {
            g: d.stats(
                [
                    block
                    for block, (k, m) in zip(blocks, cells, strict=True)
                    if g in (family(k), m)
                ],
                None,
            )
            for g in ("m3", "q9", "HumanEval", "Mbpp")
        }
        comparisons[a + "-" + b] = test
    for key, p in holm({key: t["p"] for key, t in comparisons.items()}).items():
        comparisons[key]["holm"] = p
    first = Counter()
    for k, m in cells:
        pair = [
            d.read(HERE / "runs" / f"{k}-{m}-{a}.json") for a in ("deferred", "relay")
        ]
        if all(r["packets"] for r in pair):
            first["both_requested"] += 1
            if len({r["packets"][0]["digest"] for r in pair}) == 1:
                first["same_initial_messages"] += 1
                first["different_cancellations"] += int(
                    data[k, m, "deferred"]["saved"] != data[k, m, "relay"]["saved"]
                )
    return {
        "initial_message_check": dict(first),
        "exploratory": exploratory(data, cells),
        "projected_two_stage": joint_policy(data),
        "summary": summary,
        "comparisons": comparisons,
        "graded_programs": sum(map(len, d.read(HERE / "grades.json").values())),
        "call_attempts": sum(r["requests"] for r in data.values()),
        "tokens": sum(r["tokens"] for r in data.values()),
        "reserve_e9": sum(r["reserve_e9"] for r in data.values()),
        "usd_e9": sum(r["usd_e9"] for r in data.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
