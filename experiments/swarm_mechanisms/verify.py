"""Audit stored evidence without model calls, execution of candidate programs or imports."""

import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(test, name):
    if not test:
        raise ValueError(f"Inconsistent study evidence: {name}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_live():
    spec = read("manifest.json")
    require(
        sha(ROOT / "manifest.json")
        == "0d180172ec726be5fa99f397029d1001a856083685813ddd61f8357f55d9a73f",
        "primary manifest",
    )
    for f, h in spec["files"].items():
        require(sha(ROOT.parent / f) == h, f)
    runs = read("committed.json")
    scores = read("scores.json")
    stats = read("summary.json")
    arms = ("solo", "flat", "adaptive", "evolved")
    full = {
        (i, c, a)
        for i in range(2)
        for c in ("digits", "requests", "routing")
        for a in arms
    }
    require(len(scores) == len(runs) == len(spec["plan"]) == len(full), "count")
    require(full == set(map(tuple, spec["plan"])), "pairing")
    totals = {a: Counter() for a in arms}
    matches = []
    for job, score in zip(spec["plan"], scores, strict=True):
        rep, case, arm = job
        key = f"{rep}-{case}-{arm}.json"
        p = ROOT / "runs" / key
        require(runs[key] == sha(p) == stats["sha256"][key], key)
        row = read(p)
        require(job == score["job"] == [row["rep"], row["case"], row["arm"]], job)
        require(
            hashlib.sha256(row["source"].encode()).hexdigest()
            == row["sha"]
            == score["sha"],
            key,
        )
        usage = row["usage"]
        cfg = spec["config"][arm]
        require(
            usage["model"] == cfg["model"] == "qwen/qwen3.5-9b"
            and set(usage["endpoints_used"]) == {"PrimeIntellect"},
            job,
        )
        require(
            usage["tokens"] <= cfg["max_total_tokens"] == 64000
            and max(usage["calls"], row["admitted"])
            <= cfg["orchestration"]["allocation"]["max_model_calls"]
            == 16
            and usage["cost"] <= cfg["max_cost_usd"] == 0.009
            and row["seconds"] <= cfg["max_wall_seconds"] == 420,
            job,
        )
        passed = score["accepted"] and row["public"] and row["status"] == "done"
        require(passed == score["passed"], key)
        if case == "digits" and passed:
            require(len(score["metrics"]) == 5 and min(score["metrics"]) >= 0.91, key)
        nodes = {e["actor"]: e for e in row["trace"] if e["kind"] == "branch"}
        t = totals[arm]
        t.update({k: usage[k] for k in ("cost", "tokens", "calls", "cost_estimated")})
        t.update(
            {
                "strict": int(passed),
                "workers": len(nodes),
                "n": 1,
                case: int(passed),
                "policy_runs": int(any(e["kind"] == "policy" for e in row["trace"])),
            }
        )
        for e in row["trace"]:
            if (
                e["kind"] != "preview"
                or not e["ok"]
                or e["digest"] != row["sha"]
                or not passed
            ):
                continue
            actor = e["actor"]
            if actor in nodes:
                parent = nodes[actor]["parent"]
                matches.append(
                    [
                        key,
                        nodes.get(parent, {}).get("mode", parent),
                        nodes[actor]["mode"],
                    ]
                )
    for arm, t in totals.items():
        t["cost"] = round(t["cost"], 9)
        for k, v in t.items():
            ref = stats["primary"]
            require(
                v
                == (ref["tasks"][k][arm] if k in ref["tasks"] else ref["arms"][arm][k]),
                (k, arm),
            )
    print("Strict, Requests, Digits, Lean, calls, tokens, workers, $")
    for k, t in totals.items():
        print(
            k,
            *(
                t[key]
                for key in (
                    "strict",
                    "requests",
                    "digits",
                    "routing",
                    "calls",
                    "tokens",
                    "workers",
                    "cost",
                )
            ),
        )
    print("Successful final files matching worker prechecks:", matches)
    print("Estimated trial costs", sum(t["cost_estimated"] for t in totals.values()))
    return totals


def audit_offline():
    credit = read("credit.json")
    diag = read("diagnostics.json")
    require(len(credit["tasks"]) == 15, "coalition tasks")
    for case, data in credit["tasks"].items():
        for label, game in data.items():
            values = game["coalitions"]
            require(len(values) == 16 and values[0] == 0, case)
            sums = [0] * 4
            for order in permutations(range(4)):
                mask = 0
                for i in order:
                    prev = values[mask]
                    mask |= 1 << i
                    sums[i] += values[mask] - prev
            require(
                [str(Fraction(v, 24)) for v in sums] == game["credit"], (case, label)
            )
    print("Role selection, two workers", credit["held_out"]["2"]["coverage"])
    print("Schedule changes", diag["changes"], "of", diag["groups"])
    for arm, d in diag["context"]["totals"].items():
        require(
            d
            == {
                k: sum(r[arm][k] for r in diag["context"]["pairs"].values()) for k in d
            },
            arm,
        )
    print("Shared repair starts", diag["context"]["totals"])
    trace = read("proposals.json")
    selected = read("extra.json")
    for key, item in trace.items():
        require(item["base_sha"] == read(f"runs/{key}.json")["sha"], key)
        require(0 < len(item["trace"]) <= 5, key)
        require((item["candidate"] is not None) == (key in selected), key)
        if key in selected:
            require(
                item["selected_sha"]
                == hashlib.sha256(item["candidate"].encode()).hexdigest(),
                key,
            )
            require(item["trace"][-1]["pass"] and selected[key]["pass"], key)
    archive = read("transfer.json")
    print(
        "Additional acceptances",
        len(selected),
        "Prior failures",
        len(archive),
        "prior attempts",
        sum(len(v["trace"]) > 1 for v in archive.values()),
        "passed",
        sum(read("transfer_grades.json").values()),
    )
    pros = read("prospective/results.json")
    calls = read("prospective/committed.json")
    require(set(calls) == set(pros) and len(calls) == 8, "proof tasks")
    cost = 0
    for name, h in calls.items():
        p = ROOT / "prospective" / (name + ".json")
        require(sha(p) == h, name)
        u = read(p)["usage"]
        require(u["calls"] == 1 and u["cost"] <= 0.0015, name)
        cost += u["cost"]
    print(
        "Fresh proof drafts",
        sum(x["trace"][0]["pass"] for x in pros.values()),
        "after",
        sum(bool(x["proof"]) for x in pros.values()),
        "cost",
        round(cost, 8),
    )


def audit_lean():
    results = read("control/results.json")
    manifest = read("control/manifest.json")
    require(
        set(results) == manifest["tasks"].keys() and len(results) == 16, "lemma cases"
    )
    for label in ("library", "additional"):
        totals = Counter()
        for case, arms in results.items():
            task = manifest["tasks"][case]
            if task["group"] != label:
                continue
            require(arms.keys() == task["plans"].keys(), case)
            totals["tasks"] += 1
            for arm, x in arms.items():
                checks = x["checks"]
                require(1 <= len(checks) <= 4 and not any(checks[:-1]), case)
                if checks[-1]:
                    require(x["body"] == task["plans"][arm][len(checks) - 1], case)
                    require(
                        set(x["axioms"])
                        <= {"Classical.choice", "Quot.sound", "propext"},
                        case,
                    )
                else:
                    require(len(checks) == 4 and x["body"] is None, case)
                if label == "library" and arm == "ranked":
                    require(
                        x == read("library/results.json")[case + "-retrieved"], case
                    )
                totals[arm] += int(checks[-1])
                totals[arm + "_checks"] += len(checks)
        print(label, dict(totals))


if __name__ == "__main__":
    audit_live()
    audit_offline()
    audit_lean()
