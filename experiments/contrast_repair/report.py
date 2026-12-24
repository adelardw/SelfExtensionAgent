"""Audit matched repair results using only structured records. No model or code execution."""

import functools
import hashlib
import json
import math
import operator
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("m3", "q9")
ARMS = ("single", "masked", "open")


def read(path):
    return json.loads(path.read_bytes())


def require(ok, where):
    if not ok:
        raise ValueError(where)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fingerprint(value):
    return sha(
        json.dumps(
            value, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()
    )


def sign(w, l):
    n = w + l
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def stats(blocks, seed=713518):
    """blocks are (stratum, task id, cell difference), including zeros."""
    strata = defaultdict(Counter)
    n = plus = minus = 0
    for s, k, d in blocks:
        strata[s][k] += d
        n += 1
        plus += int(d > 0)
        minus += int(d < 0)
    groups = [list(c.values()) for _, c in sorted(strata.items())]
    flat = functools.reduce(operator.iadd, groups, [])
    w = sum(x > 0 for x in flat)
    l = sum(x < 0 for x in flat)
    result = {
        "n": n,
        "cell_wins": plus,
        "cell_losses": minus,
        "task_wins": w,
        "task_losses": l,
        "task_ties": len(flat) - w - l,
        "diff": round(100 * sum(flat) / n, 6) if n else None,
        "p": sign(w, l),
    }
    if n and seed is not None:
        # Fixed sized, equal-endpoint task blocks. Repeated differences have binomial counts.
        rng = random.Random(seed)
        draws = sorted(
            sum(sum(rng.choices(g, k=len(g))) for g in groups) for _ in range(10000)
        )
        result["ci"] = [round(draws[j] * 100 / n, 6) for j in (249, 9749)]
    return result


def group(k):
    return "evalplus" if k.startswith(("Mbpp_", "HumanEval_")) else "quix"


def rows():
    p = read(HERE / "plan.json")
    for name, digest in p["files"].items():
        require(sha((HERE.parent / name).read_bytes()) == digest, name)
    seal = read(HERE / "seal.json")
    public = read(HERE / "public.json")
    grades = read(HERE / "grades.json")
    expected = {(k, m, a) for k in public for m in MODELS for a in ARMS}
    require(
        len(p["jobs"]) == len(seal) == len(expected) == 360
        and set(map(tuple, p["jobs"])) == expected,
        "blocks",
    )
    require(set(grades) == set(public), "graded tasks")
    require(set(seal) == {f.stem for f in (HERE / "runs").glob("*.json")}, "runs")
    tasks = defaultdict(set)
    sources = defaultdict(set)
    out = {}
    for k, m, a in p["jobs"]:
        key = f"{k}-{m}-{a}"
        path = HERE / "runs" / (key + ".json")
        d = public[k]
        require(sha(path.read_bytes()) == seal[key], key)
        row = read(path)
        require(
            row["job"] == [k, m, a] and row["seed"] == fingerprint(d["seeds"][m]),
            "seed",
        )
        tasks[k, m].add(row["task"])
        out[k, m, a] = measures(row, k, m, a, d, p["config"], grades, sources)
    require(all(len(v) == 1 for v in tasks.values()), "unmatched prompts")
    require(all(set(grades[k]) == ids for k, ids in sources.items()), "missing grade")
    return out


def held_ok(item):
    return all(item["held"]) if "held" in item else item["passed"] == item["total"]


def measures(row, k, m, a, d, config, grades, sources):
    """Same assignment-level checks for repair and admission, with both audit formats."""
    require(
        row["probes"][0]["passed"] == d["passed"][m]
        and row["probes"][0]["digest"] == row["seed"]
        and not all(d["passed"][m])
        and row["anchors"] == 1,
        "rejected seed",
    )
    cfg = config[m][a]
    use = row["usage"]
    require(
        use["model"] == cfg["model"]
        and set(use["endpoints_used"])
        <= {"q9": {"PrimeIntellect"}, "m3": {"Mistral"}}[m],
        "provider",
    )
    # The meter records admission before its final local budget check.
    # Retain this attempt in every denominator but never infer a delivery.
    sent = [t["actor"] for t in row["packets"]]
    preflight_stop = (
        row["status"] == "paused"
        and row["stop"] == "budget_or_provider"
        and row["actors"] == sent + ["main"]
        and (
            use["calls"] == len(sent)
            or (
                use["cost_estimated"]
                and use["calls"] + 1 == len(sent)
                # A malformed metered stream can precede a later local
                # refusal even when a worker owned the earlier request.
                and any(
                    [actor, "ValueError", None] in row["problems"][:-1]
                    for actor in sent
                )
            )
        )
        and row["problems"][-1:] == [["main", "BudgetExceeded", None]]
    )
    require(row["actors"] == sent or preflight_stop, "packing order")
    children = sum(actor != "main" for actor in row["actors"])
    require(a != "single" or not children, "single")
    recorded = Counter(
        (t["actor"], t["edge"], t["source"], t["fact_digest"]) for t in row["exchanges"]
    )
    packed = Counter((t["actor"], *e) for t in row["packets"] for e in t["edges"])
    require(
        not (packed - recorded)
        and (
            a == "open"
            or (a == "relay" and all(e == "peer_evidence" for _, e, _, _ in packed))
            or not packed
        ),
        "diagnostics",
    )
    within = (
        row["peak"] <= 1
        and len(row["actors"]) <= 6
        and use["calls"] <= 6
        and 0 <= use["tokens"] <= cfg["max_total_tokens"]
        and 0 <= use["cost"] <= cfg["max_cost_usd"]
        and 0 <= row["seconds"] <= cfg["max_wall_seconds"]
    )
    good = set()
    for id, source in row["sources"].items():
        require(fingerprint(source) == id, "revision")
        sources[k].add(id)
        item = grades[k][id]
        if "held" in item:
            require(
                len(item["held"]) == d["held"] > 0
                and all(type(v) is bool for v in item["held"]),
                "held vector",
            )
        else:
            require(
                item["total"] == d["held"] > 0
                and type(item["passed"]) is int
                and 0 <= item["passed"] <= item["total"],
                "held count",
            )
        require(
            len(item["public"]) == len(d["tests"]) > 0
            and all(type(v) is bool for v in item["public"]),
            "grade lengths",
        )
        if held_ok(item) and all(item["public"]) and item["status"] == ["checked"] * 2:
            good.add(id)
    final = row["final"]
    require(final is None or final in row["sources"], "final")
    require(
        all(p["digest"] in row["sources"] for p in row["probes"]),
        "probe provenance",
    )
    live = bool(row["public"] and row["status"] == "done" and final)
    ok = live and final in good and within
    held_reject = (
        live and all(grades[k][final]["public"]) and not held_ok(grades[k][final])
    )
    depth = max([0] + [v["depth"] for v in row["agents"]])
    return dict(
        n=1,
        live=int(live),
        within=int(within),
        strict=int(ok),
        held_reject=int(held_reject),
        any_good=int(bool(good)),
        missed=int(bool(good) and not ok),
        strict_file=int(final in good),
        requests=len(row["actors"]),
        workers=int(bool(children)),
        worker_requests=children,
        depth2=int(depth >= 2),
        maxdepth=depth,
        worker_candidates=sum(q["actor"].startswith("mind-") for q in row["probes"]),
        peer=sum(c for (_, e, _, _), c in packed.items() if e == "peer_evidence"),
        parent=sum(c for (_, e, _, _), c in packed.items() if e == "parent_evidence"),
        exposed=int(bool(packed)),
        peer_window=row["events"].get("peer-window", 0),
        probes=len(row["probes"]),
        seconds=row["seconds"],
        usd_e9=round(use["cost"] * 1e9),
        estimated=int(use["cost_estimated"]),
        limited=int(any(e[-1] == 429 for e in row["problems"])),
        truncated=int(any(e[1] == "OutputBudgetExceeded" for e in row["problems"])),
        **{
            x: use[x]
            for x in (
                "tokens",
                "tokens_in",
                "tokens_out",
                "cached_tokens",
                "calls",
                "failed_requests",
                "truncated_outputs",
                "reasoning_tokens",
            )
        },
    )


def describe(rows):
    results = {
        k: sum(r[k] for r in rows) for k in rows[0] if k not in ("seconds", "maxdepth")
    }
    results["seconds_median"] = round(statistics.median(r["seconds"] for r in rows), 4)
    results["maxdepth"] = max(r["maxdepth"] for r in rows)
    return results


def report():
    data = rows()
    cells = sorted({(k, m) for k, m, a in data})
    summary = {}
    for name in (
        "all",
        "q9",
        "m3",
        "quix",
        "evalplus",
        "quix-m3",
        "quix-q9",
        "evalplus-m3",
        "evalplus-q9",
    ):
        current = [
            (k, m) for k, m in cells if name in ("all", m, group(k), group(k) + "-" + m)
        ]
        summary[name] = {a: describe([data[k, m, a] for k, m in current]) for a in ARMS}
    comparisons = {}
    for a, b in [("open", "single"), ("open", "masked"), ("masked", "single")]:

        def diffs(key, c=tuple(cells), a=a, b=b):
            return [
                (group(k), k, data[k, m, a][key] - data[k, m, b][key]) for k, m in c
            ]

        clean = [
            (k, m)
            for k, m in cells
            if not (data[k, m, a]["limited"] or data[k, m, b]["limited"])
        ]
        missing = [
            sum(
                r["limited"] and not r["strict"]
                for (k, m, t), r in data.items()
                if t == arm
            )
            for arm in (a, b)
        ]
        st = stats(diffs("strict"))
        gap = st["cell_wins"] - st["cell_losses"]
        st["limited_range"] = [
            round((gap - missing[1]) * 100 / len(cells), 6),
            round((gap + missing[0]) * 100 / len(cells), 6),
        ]
        st["clean_sensitivity"] = stats(diffs("strict", clean), None)
        st["file_sensitivity"] = stats(diffs("strict_file"), None)
        st["within_model"] = {
            m: stats(diffs("strict", [i for i in cells if i[1] == m]), None)
            for m in MODELS
        }
        comparisons[a + "-" + b] = st
    return {
        "summary": summary,
        "comparisons": comparisons,
        "graded_programs": sum(map(len, read(HERE / "grades.json").values())),
        "call_attempts": sum(r["requests"] for r in data.values()),
        "tokens": sum(r["tokens"] for r in data.values()),
        "usd_e9": sum(r["usd_e9"] for r in data.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
