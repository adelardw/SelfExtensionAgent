"""Reconstruct the paired, shared-proposal study from local artifacts only."""

import hashlib
import json
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def metrics(calls):
    return {
        "attempts": len(calls),
        "calls": sum(row["usage"]["calls"] for row in calls),
        "tokens": sum(row["usage"]["tokens"] for row in calls),
        "usd": round(sum(row["usage"]["cost"] for row in calls), 8),
        "problems": sum(
            bool(row["error"] or row["problems"] or row["usage"]["failed_requests"])
            for row in calls
        ),
        "estimated": sum(int(row["usage"]["cost_estimated"]) for row in calls),
    }


def audit_cell(cell, passed, proposals):
    used = cell["used"]
    events = cell["events"]
    asked = [e for e in events if e["kind"] == "ask"]
    tests = [e for e in events if e["kind"] == "verify"]
    returned = [e for e in events if e["kind"] == "return"]
    if (
        len(used) != len(asked)
        or len(used) > 4
        or len(tests) > 24
        or len(tests) != cell["checks"]
    ):
        raise ValueError("Invalid budget")
    if len(returned) != int(bool(cell["source"])) or (passed and not returned):
        raise ValueError("Orphan outcome")
    checked = {}
    parents = {}
    for e in events:
        if e["kind"] == "ask":
            if e["parent"] != "root" and e["parent"] not in parents:
                raise ValueError("Missing or future parent")
            parents[e["actor"]] = e["units"]
        if e["kind"] in {"verify", "reuse"}:
            binding = (e["check"], tuple(sorted(e["bindings"].items())))
            if e["kind"] == "verify":
                if binding in checked:
                    raise ValueError("Duplicate charge")
                checked[binding] = e["ok"]
            if checked.get(binding) != e["ok"]:
                raise ValueError("Unwitnessed reuse")
        if e["kind"] == "return":
            if not checked.get(("*", tuple(sorted(e["bindings"].items())))):
                raise ValueError("Unchecked integration")
            if any(
                parents[actor][k] != e["bindings"][k]
                for k, actor in e["actors"].items()
            ):
                raise ValueError("Wrong producer")
    actors = returned[0]["actors"] if returned else {}
    bindings = returned[0]["bindings"] if returned else {}
    mixed = bool(returned) and not any(e["units"] == bindings for e in asked)
    if mixed and len(set(actors.values())) < 2:
        raise ValueError("Invalid mixture")
    stats = metrics([proposals[k] for k in used])
    if stats["tokens"] > 36000 or stats["usd"] > 0.006 or cell["invalid"]:
        raise ValueError("Check limits or inconclusive evidence")
    return {
        **stats,
        "checks": len(tests),
        "public": int(bool(returned)),
        "strict": int(passed),
        "reuse": sum(e["kind"] == "reuse" for e in events),
        "feedback_bytes": sum(e["bytes"] for e in asked),
        "repairs": sum(e["role"] == "repair" for e in asked),
        "restarts": sum(
            e["role"] == "boundary" and e["actor"] == "node-4" for e in asked
        ),
        "observations": sum(e["kind"] == "observe" for e in events),
        "mixed": int(mixed),
        "strict_mixed": int(mixed and passed),
    }


def contrast(left, right):
    w = sum(x > y for x, y in zip(left, right, strict=True))
    l = sum(x < y for x, y in zip(left, right, strict=True))
    return {
        "wins": w,
        "losses": l,
        "ties": len(left) - w - l,
        "p": sum(comb(w + l, k) for k in range(w, w + l + 1)) / 2 ** (w + l),
    }


def summary():
    m = read(ROOT / "manifest.json")
    if (
        hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest()
        != "ccb9db2ed9ea3f10baa6ef960cda5236f9853952477112d32dadee8b7b7c5007"
    ):
        raise ValueError("Unexpected manifest")
    for path, sha in m["files"].items():
        if hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest() != sha:
            raise ValueError("Unexpected generator")
    files = {p.stem: read(p) for p in (ROOT / "calls").glob("*.json")}
    sums = read(ROOT / "selections.json")
    scores = read(ROOT / "scores.json")
    cases = m["cases"]
    arms = m["arms"]
    grades = {(r["case"], r["arm"]): r["ok"] for r in scores}
    if (
        len(scores) != len(cases) * len(arms)
        or len(grades) != len(scores)
        or set(grades) != {(c, a) for c in cases for a in arms}
    ):
        raise ValueError("Unpaired design")
    used = set()
    results = {}
    for case in cases:
        cells = {}
        for arm in arms:
            key = f"{case}-{arm}"
            row = read(ROOT / "selection" / (key + ".json"))
            if (
                row["case"] != case
                or row["arm"] != arm
                or fingerprint(row) != sums[key]
            ):
                raise ValueError("Wrong selection")
            if type(grades[case, arm]) is not bool:
                raise ValueError("Inconclusive grade")
            cells[arm] = row
            used.update(row["used"])
            results[key] = audit_cell(row, grades[case, arm], files)
        for arm, span in (("pool", 4), ("broadcast", 2), ("selective", 2), ("solo", 1)):
            if cells[arm]["used"][:span] != cells["flat"]["used"][:span]:
                raise ValueError("Uncoupled prefix")
        if (
            cells["flat"]["source"]
            and cells["flat"]["source"] != cells["pool"]["source"]
        ):
            raise ValueError("Incumbent lost")
    if (
        used != files.keys()
        or len(files) > m["physical_cap"]
        or len(sums) != len(scores)
    ):
        raise ValueError("Orphan requests")
    totals = {"physical": metrics(list(files.values())), "rows": results}
    for split in ("fresh", "development"):
        names = [c for c in cases if (c in m["fresh"]) == (split == "fresh")]
        values = {a: [results[f"{c}-{a}"]["strict"] for c in names] for a in arms}
        agg = {}
        for a in arms:
            total = Counter()
            for c in names:
                total.update(results[f"{c}-{a}"])
            total["usd"] = round(total["usd"], 8)
            agg[a] = dict(total)
        totals[split] = {
            "n": len(names),
            "cases": names,
            "values": values,
            "arms": agg,
            "selective_vs": {
                a: contrast(values["selective"], values[a]) for a in arms[:-1]
            },
            "pool_vs_flat": contrast(values["pool"], values["flat"]),
        }
    return totals


if __name__ == "__main__":
    report = summary()
    file = ROOT / "report.json"
    if file.exists():
        if read(file) != report:
            raise ValueError("Reconstruction mismatch")
    else:
        with file.open("x") as f:
            f.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("Physical", report["physical"])
    for split in ("fresh", "development"):
        print(split, report[split]["cases"])
        for a, t in report[split]["arms"].items():
            print(
                a,
                report[split]["values"][a],
                *(
                    t[k]
                    for k in (
                        "strict",
                        "public",
                        "attempts",
                        "tokens",
                        "checks",
                        "repairs",
                        "restarts",
                        "feedback_bytes",
                        "strict_mixed",
                    )
                ),
            )
