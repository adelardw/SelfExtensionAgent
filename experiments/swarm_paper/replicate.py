"""Independent score and sensitivity reconstruction. Run as python replicate.py in the supplement."""

import csv
import hashlib
import json
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path

if __package__:
    from .sensitivity import certified_shift, costs, profile
else:
    from sensitivity import certified_shift, costs, profile

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "flat", "adaptive", "evolved")


def pairwise(rows, field):
    result = {}
    tasks = sorted({r["case"] for r in rows})
    counts = Counter((r["case"], r["arm"]) for r in rows if r[field])
    for arm in ARMS[:-1]:
        gaps = [counts[t, "evolved"] - counts[t, arm] for t in tasks]
        wins = sum(d > 0 for d in gaps)
        losses = sum(d < 0 for d in gaps)
        n = wins + losses
        result[arm] = {
            "wins": wins,
            "losses": losses,
            "ties": len(gaps) - n,
            "p": sum(comb(n, i) for i in range(wins, n + 1)) / 2**n,
        }
    floor = 0
    for i, k in enumerate(sorted(result, key=lambda a: result[a]["p"])):
        floor = min(1.0, max(floor, (3 - i) * result[k]["p"]))
        result[k]["holm"] = floor
    return result


def summarize(rows, field):
    def group(key):
        return {
            str(x): {
                arm: sum(r[field] for r in rows if r["arm"] == arm and r[key] == x)
                for arm in ARMS
            }
            for x in sorted({r[key] for r in rows})
        }

    tests = pairwise(rows, field)
    stable = (
        bool(rows)
        and all(t["holm"] < 0.05 for t in tests.values())
        and all(
            block["evolved"] > max(block[a] for a in ARMS[:-1])
            for key in ("rep", "domain")
            for block in group(key).values()
        )
    )
    return {
        "by_task": group("case"),
        "by_domain": group("domain"),
        "by_repeat": group("rep"),
        "tests": tests,
        "sustained": stable,
        "wins": {a: sum(r[field] for r in rows if r["arm"] == a) for a in ARMS},
    }


def reconstruct(rows):
    if not rows:
        raise ValueError("Empty archive")
    output = {}
    for cohort, n in [("pilot", 6), ("transfer", 9)]:
        rr = [r for r in rows if r["cohort"] == cohort]
        keys = {(r["case"], r["arm"], r["rep"]) for r in rr}
        cases = {r["case"] for r in rr}
        if (
            len(cases) != n
            or len(rr) != n * 8
            or keys != set(product(cases, ARMS, range(2)))
        ):
            raise ValueError("Missing or repeated trial")
        for r in rr:
            if (
                any(
                    r[k] not in (0, 1)
                    for k in ("public", "passed", "work", "accepted", "problems")
                )
                or r["work"] != int(r["public"] and r["status"] == "done")
                or r["stress"] not in ((0, 1) if cohort == "pilot" else (-1,))
                or r["stress"] > r["passed"]
                or r["rejected"] != int(r["public"] and not r["accepted"])
                or len(r["sha"]) != 64
                or any(c not in "0123456789abcdef" for c in r["sha"])
            ):
                raise ValueError("Invalid trial fields")
            if r["passed"] != int(
                r["accepted"] and r["public"] and r["status"] == "done"
            ):
                raise ValueError("Score inconsistency")
            if (
                r["tokens"] > 64000
                or max(r["admitted"], r["calls"]) > 16
                or min(
                    r[k]
                    for k in ("tokens", "admitted", "calls", "cost_e9", "seconds_ms")
                )
                < 0
                or r["cost_e9"] > 9000000
                or r["seconds_ms"] > 420000
            ):
                raise ValueError("Budget overrun")
        excluded = {(r["case"], r["rep"]) for r in rr if r["problems"]}
        complete = [r for r in rr if (r["case"], r["rep"]) not in excluded]
        stats = {
            "n": len(rr),
            "primary": summarize(rr, "passed"),
            "work": summarize(rr, "work"),
            "complete_blocks": summarize(complete, "passed"),
            "n_blocks": len(complete) // 4,
            "totals": {
                a: {
                    k: sum(r[k] for r in rr if r["arm"] == a)
                    for k in (
                        "tokens",
                        "admitted",
                        "calls",
                        "cost_e9",
                        "estimated",
                        "workers",
                        "delegated",
                        "selected",
                        "retained",
                        "local_proof",
                        "previews",
                        "policy",
                        "truncated",
                        "problems",
                        "public",
                        "passed",
                        "work",
                        "worker_solved",
                        "worker_bytes",
                        "first_pass",
                        "rejected",
                    )
                }
                for a in ARMS
            },
            "sensitivity": {
                a: certified_shift(rr, "evolved", a, "work", "passed")
                for a in ARMS[:-1]
            },
            "final_bounds": {a: profile(costs(rr, "evolved", a)) for a in ARMS[:-1]},
        }
        if cohort == "pilot":
            stats["stress"] = summarize(rr, "stress")
            stats["stress_bounds"] = {
                a: certified_shift(rr, "evolved", a, "passed", "stress")
                for a in ARMS[:-1]
            }
        output[cohort] = stats
    if len(rows) != 120:
        raise ValueError("Unexpected rows")
    return output


def load():
    with (ROOT / "trials.csv").open(newline="", encoding="utf-8") as f:
        return [
            {
                k: (
                    v
                    if k in {"case", "domain", "arm", "status", "sha", "cohort", "stop"}
                    else int(v)
                )
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def main():
    report = reconstruct(load())
    if report != json.loads((ROOT / "results.json").read_bytes()):
        raise ValueError("Report disagrees with primary data")
    for cohort, stats in report.items():
        print(
            cohort, stats["primary"]["wins"], "sustained", stats["primary"]["sustained"]
        )
    print(
        "trials.csv SHA256",
        hashlib.sha256((ROOT / "trials.csv").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
