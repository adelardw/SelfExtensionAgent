"""Recompute paired results offline using only the Python standard library."""

import hashlib
import json
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "feedback", "utility")
PINS = {
    "initial": (
        "2ddcbb30871b17c6ac296ef97d316ba2701716b61e6f363da2f0fb141b3416c6",
        "6f1e74f2d2088306f62c8eb3fd738eb11dd11ccb4da9a75fb05bf31b886196ad",
        "f3b60ca55fda8660ce5620c55b882a96f4b4f66625588147e641cfac57644919",
    ),
    "revision": (
        "3c411c33c4646671f8bc2fdb5628bdf5d7f577e7b608a1399575800123bd8311",
        "2b6876d13ec220bb6c4219dce5517dc47d16082c1f25e329f04f776ef2c9ae34",
        "b116ca73449dafd6e7db4bf58fcc90ac9692ab61a9ad0ddfbe27b3b233849273",
    ),
    "marker": (
        "6f9a7dafd779790b6f4eea2290fa21f37fb5890ade1ff551fc54ad98fb6f0a0b",
        "05a97066bd6385eef3165ed6fd9ee05dc979e313d482b309e578d3d751fc7da4",
        "d23fbd04b38d1533ebb7b2e17ace6a1e3a3aa6ed66cec63b9041ff529191c96c",
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(f"Evidence mismatch: {message}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audit_row(row, score, job, cfg, domain, revised):
    rep, case, arm = job
    u = row["usage"]
    trace = row["trace"]
    digest = hashlib.sha256(row["source"].encode()).hexdigest()
    check(
        job == [row["rep"], row["case"], row["arm"]] == score["job"]
        and domain == row["domain"]
        and digest == row["sha"] == score["sha"],
        job,
    )
    blocked = sum(
        name == "BudgetExceeded" and status is None
        for _, name, status in row["problems"]
    )
    calls = row["admitted"] - blocked
    check(
        0
        <= u["calls"]
        <= calls
        <= cfg["orchestration"]["allocation"]["max_model_calls"]
        == 10
        and calls - u["calls"] <= len(row["problems"]) - blocked
        and u["model"] == cfg["model"] == "qwen/qwen3.5-9b"
        and (u["calls"] > 0 or u["failed_requests"] > 0)
        and set(u["endpoints_used"]) == ({"PrimeIntellect"} if u["calls"] else set())
        and sum(u["endpoints_used"].values()) == u["calls"]
        and cfg["orchestration"]["same_model"]
        and cfg["orchestration"]["cloud_slots"] == 1
        and not cfg["orchestration"]["decision"]["max_calls"]
        and not cfg["orchestration"]["critic"]["enabled"]
        and not cfg["learn"]
        and not cfg["provider_retries"]
        and u["tokens_in"] + u["tokens_out"]
        == u["tokens"]
        <= cfg["max_total_tokens"]
        == 42000
        and 0 <= u["cost"] <= cfg["max_cost_usd"] == 0.006
        and row["seconds"] <= cfg["max_wall_seconds"] == 420,
        job,
    )
    check(
        trace[-1]["kind"] == "accounting"
        and not any(e["kind"] == "replay" for e in trace),
        job,
    )
    if revised:
        b = trace[-1]["budget"]
        check(
            b["main_calls"] + b["auxiliary_calls"] == calls
            and not b["reserved"]
            and b["accounted"] + b["remaining"] == 42000
            and b["accounted"] >= u["tokens"],
            job,
        )
    workers = [e for e in trace if e["kind"] == "branch"]
    previews = [e for e in trace if e["kind"] == "preview"]
    actions = [e for e in trace if e["kind"] == "utility"]
    observations = [e for e in trace if e["kind"] == "utility-result"]
    check(arm != "solo" or not workers and not previews, job)
    check(arm == "utility" or not (actions or observations), job)
    if arm == "utility":
        selected = []
        for decision in actions:
            best = max(decision["estimates"], key=lambda a: a["per_k"])
            expected = (
                best["role"] if best["per_k"] > decision["threshold"] else "return"
            )
            check(expected == decision["action"], job)
            if expected != "return":
                selected.append(expected)
        check(
            selected
            == [e["role"] for e in observations]
            == [w["mode"] for w in workers],
            job,
        )
    for worker in workers:
        sent = [
            e
            for e in trace
            if e["kind"] == "delivery" and e["actor"] == worker["actor"]
        ]
        check(
            len(sent) == 1 and sent[0]["payload_bytes"] == worker["context_bytes"], job
        )
        if worker["mode"] in ("reason", "implement"):
            check(
                not {"failure", "draft", "untrusted_examples"}.intersection(
                    sent[0]["fields"]
                ),
                job,
            )
    actual = bool(score["accepted"] and row["public"] and row["status"] == "done")
    check(score["passed"] == actual, job)
    if score["accepted"] and domain == "math":
        check(
            set(score["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"}, job
        )
    if score["accepted"] and domain == "ml":
        check(
            len(score["metrics"]) == 5
            and min(score["metrics"])
            >= {"seeds": 0.88, "ionosphere": 0.89, "banknote": 0.98, "sonar": 0.76}[
                case
            ],
            job,
        )
    return {
        "arm": arm,
        "case": case,
        "rep": rep,
        "domain": domain,
        "passed": int(actual),
        "public": int(row["public"]),
        "calls": u["calls"],
        "unconfirmed": calls - u["calls"] - u["failed_requests"],
        "failed_requests": u["failed_requests"],
        "truncated": u["truncated_outputs"],
        "blocked": blocked,
        "reported_tokens": u["tokens"],
        "usd": u["cost"],
        "estimated_cost_runs": int(u["cost_estimated"]),
        "seconds": row["seconds"],
        "checks": trace[-1]["checks"],
        "previews": len(previews),
        "branches": len(workers),
        "decisions": len(actions),
        "returns": sum(e["action"] == "return" for e in actions),
        "branch_tokens": sum(e["tokens"] for e in observations),
        "rewrites": sum(
            e["kind"] == "local-proof" and e.get("strategy") == "rewrite" for e in trace
        ),
        "final_match": [
            e["actor"] for e in previews if e["digest"] == digest and e["ok"]
        ],
    }


def paired(table, baseline):
    changes = {k: row["utility"] - row[baseline] for k, row in table.items()}
    w = sum(v > 0 for v in changes.values())
    l = sum(v < 0 for v in changes.values())
    n = w + l
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)
    return {"wins": w, "losses": l, "ties": len(changes) - n, "two_sided_sign_p": p}


def report(name):
    root = ROOT if name == "initial" else ROOT / name
    files = [root / (k + ".json") for k in ("manifest", "committed", "scores")]
    check(tuple(map(sha, files)) == PINS[name], name)
    spec, hashes, scores = map(read, files)
    check(hashes == {p.name: sha(p) for p in (root / "runs").glob("*.json")}, name)
    for path, h in spec["files"].items():
        check(sha(ROOT.parent / path) == h, path)
    cases = spec["projects"]
    n = 1 if name == "marker" else 2
    plan = {(i, k, a) for k in cases for i in range(n) for a in ARMS}
    check(
        len(plan) == len(hashes) == len(spec["plan"]) == (12 if n == 1 else 36)
        and set(map(tuple, spec["plan"])) == plan,
        name,
    )
    rows = []
    for job, score in zip(spec["plan"], scores, strict=True):
        rep, case, arm = job
        path = root / "runs" / f"{rep}-{case}-{arm}.json"
        check(path.with_suffix(".started").is_file(), job)
        rows.append(
            audit_row(
                read(path),
                score,
                job,
                spec["config"][arm],
                cases[case]["domain"],
                name != "initial",
            )
        )
    totals = {}
    for arm in ARMS:
        counts = Counter()
        for row in rows:
            if row["arm"] == arm:
                counts.update(
                    {
                        k: v
                        for k, v in row.items()
                        if isinstance(v, (int, float)) and k != "rep"
                    }
                )
        totals[arm] = {k: round(v, 8) for k, v in counts.items()}

    def group(field, values):
        return {
            str(x): {
                arm: sum(r["passed"] for r in rows if r[field] == x and r["arm"] == arm)
                for arm in ARMS
            }
            for x in values
        }

    tasks = group("case", cases)
    domains = group("domain", sorted({row["domain"] for row in rows}))
    rounds = group("rep", range(n))
    interrupted = {
        (r["case"], r["rep"]) for r in rows if r["unconfirmed"] or r["failed_requests"]
    }
    matched = [r for r in rows if (r["case"], r["rep"]) not in interrupted]
    consistent = all(
        t["utility"] > max(t["solo"], t["feedback"])
        for t in [*domains.values(), *rounds.values()]
    )
    return {
        "summary": totals,
        "tasks": tasks,
        "domains": domains,
        "rounds": rounds,
        "sensitivity": {
            "complete_triplets": len(matched) // 3,
            "excluded": sorted(f"{i}-{k}" for k, i in interrupted),
            "passed": {
                a: sum(r["passed"] for r in matched if r["arm"] == a) for a in ARMS
            },
        },
        "consistent": consistent if n == 2 else None,
        "paired": {a: paired(tasks, a) for a in ARMS[:2]} if n == 2 else None,
        "rows": rows,
    }


if __name__ == "__main__":
    for name in PINS:
        data = report(name)
        path = (ROOT if name == "initial" else ROOT / name) / "report.json"
        if path.exists():
            check(read(path) == data, path.name)
        else:
            with path.open("x") as f:
                f.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
        print(
            name, json.dumps({k: v for k, v in data.items() if k != "rows"}, indent=2)
        )
