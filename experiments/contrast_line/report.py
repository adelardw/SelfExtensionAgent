"""Offline evaluation from request receipts. Predictions are normalized token hashes."""

import json
import random
import re
from collections import Counter, defaultdict

from .design import HERE, MODELS, dump, files


def choose(values):
    counts = Counter(x for x in values if x)
    return max(counts, key=counts.get, default=None)


def tail(values):
    counts = Counter({0: 1})
    for x in values:
        after = Counter()
        for v, n in counts.items():
            after[v - x] += n
            after[v + x] += n
        counts = after
    return sum(n for v, n in counts.items() if abs(v) >= abs(sum(values))) / 2 ** len(
        values
    )


def paired(data, arm):
    issues = defaultdict(list)
    endpoints = defaultdict(list)
    repos = Counter()
    for (i, m, a), result in sorted(data.items()):
        if a != "D":
            continue
        d = result["hit"] - data[i, m, arm]["hit"]
        issues[i].append(d)
        endpoints[m].append(d)
        repos[i.rsplit("-", 1)[0]] += d
    units = [sum(d) for d in issues.values()]
    n = len(units)
    rng = random.Random(827953)
    draws = sorted(50 * sum(rng.choices(units, k=n)) / n for _ in range(10000))
    return {
        "pp": 50 * sum(units) / n,
        "p": tail(units),
        "repository_p": tail(list(repos.values())),
        "ci_pp": [draws[249], draws[9749]],
        "won": sum(x > 0 for x in units),
        "lost": sum(x < 0 for x in units),
        "tied": units.count(0),
        "by_endpoint_pp": {m: 100 * sum(v) / len(v) for m, v in endpoints.items()},
        "repository_net_hits": dict(sorted(repos.items())),
    }


def analyze(plan, records):
    cases = plan["cases"]
    if (
        len(cases) != 53
        or len(records) != len(plan["jobs"])
        or len(records) != len(cases) * 6
        or plan["files"] != files()
    ):
        raise ValueError("coverage or version mismatch")
    data = {}
    debit = 0
    for job, record in zip(plan["jobs"], records, strict=True):
        i, m, a = job
        if (
            record["job"] != job
            or (i, m, a) in data
            or a not in "ABD"
            or m not in MODELS
            or i not in cases
        ):
            raise ValueError("job")
        rows = record["rows"]
        if not rows:
            if record.get("interrupted") is not True:
                raise ValueError("empty")
            debit += 1_500_000
        else:
            roles = [x["role"] for x in rows]
            if (
                len(rows) not in (2, 3)
                or (a == "A" and set(roles) != {0})
                or (a == "B" and roles != [0, 1, 2])
                or (
                    a == "D"
                    and (
                        len(set(roles)) != len(roles) or not set(roles) <= set(range(6))
                    )
                )
            ):
                raise ValueError("roles")
            same = bool(
                rows[0]["prediction"] and rows[0]["prediction"] == rows[1]["prediction"]
            )
            if len(rows) != (2 if same and a != "B" else 3):
                raise ValueError("stop")
            for n, x in enumerate(rows):
                if x["actor"] != ("main" if a == "A" else "mind-" + str(n + 1)):
                    raise ValueError("actor")
                if not re.fullmatch("[0-9a-f]{64}", x["request"]):
                    raise ValueError("request")
                if x["status"] == "ok":
                    if (
                        not x["model"].lower().startswith(MODELS[m][0])
                        or x["provider"].lower() != MODELS[m][1]
                        or not 0 <= x["usd_e9"] <= 500_000
                        or not 0 < x["tokens"] <= 2500
                    ):
                        raise ValueError("meter")
                    if x["prediction"] and not re.fullmatch(
                        "[0-9a-f]{64}", x["prediction"]
                    ):
                        raise ValueError("prediction")
                    debit += x["usd_e9"]
                elif (
                    x["status"]
                    in (
                        "transport",
                        "http429",
                        "http408",
                        "http500",
                        "http502",
                        "http503",
                        "http504",
                    )
                    and x["prediction"] is None
                ):
                    debit += 500_000
                else:
                    raise ValueError("unscorable transport")
        for arm in ("B", "C") if a == "B" else (a,):
            part = rows[:2] if arm == "C" and rows and same else rows
            preds = [x["prediction"] for x in part]
            chosen = choose(preds)
            data[i, m, arm] = {
                "hit": int(chosen == cases[i][1]),
                "available": int(cases[i][1] in preds),
                "calls": len(part),
                "tokens": sum(x.get("tokens", 0) for x in part),
                "errors": sum(x["status"] != "ok" for x in part),
                "interrupted": int(not rows),
                "usd_e9": sum(x.get("usd_e9", 0) for x in part),
            }
        if a == "B" and data[i, m, "B"]["hit"] != data[i, m, "C"]["hit"]:
            raise ValueError("changed verdict")
    if debit > 500_000_000:
        raise ValueError("cap")

    def totals(endpoint):
        return {
            arm: dict(
                sum(
                    (
                        Counter(v)
                        for (_, m, a), v in data.items()
                        if a == arm and (not endpoint or endpoint == m)
                    ),
                    Counter(),
                )
            )
            for arm in "ABCD"
        }

    primary = paired(data, "C")
    secondary = paired(data, "A")
    return {
        "physical_debit_e9": debit,
        "all": totals(None),
        "endpoints": {m: totals(m) for m in MODELS},
        "primary": primary,
        "secondary": secondary,
        "promising": primary["p"] < 0.05
        and min(primary["by_endpoint_pp"].values()) > 0
        and secondary["pp"] > 0,
    }


def report():
    return analyze(
        *[
            json.loads((HERE / file).read_bytes())
            for file in ("plan.json", "receipts.json")
        ]
    )


if __name__ == "__main__":
    print(dump(report()), end="")
