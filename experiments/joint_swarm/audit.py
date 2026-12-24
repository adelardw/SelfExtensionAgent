"""Standard library only. Check receipt hashes, endpoints, totals and paired signs.
Never imports the harness, executes a generated answer or accesses the network.
"""

import hashlib
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(obj):
    data = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require(value, label):
    if not value:
        raise ValueError(f"Mismatch in {label}")


def audit(folder, report, n):
    plan = read(folder / "manifest.json")
    scores = read(folder / "scores.json")
    require(
        digest(plan) == report["manifest"] and digest(scores) == report["scores"],
        folder.name,
    )
    jobs = [tuple(job) for row in plan["order"] for job in row]
    models = list(dict.fromkeys(job[1] for job in jobs))
    arms = ["solo", "previous", "recursive"]
    require(
        len(models) == 2
        and len(jobs) == n
        and set(jobs)
        == {(t, m, a) for t in plan["tasks"] for m in models for a in arms},
        "plan",
    )
    raw = {}
    for path in folder.glob("*-*.json"):
        row = read(path)
        key = (row["case"], row["model"], row["arm"])
        require(key not in raw and key in jobs, path.name)
        raw[key] = row
    require(len(raw) == len(scores["rows"]) == len(report["rows"]) == n, "count")
    outcomes = {}
    for v, z in zip(scores["rows"], report["rows"], strict=True):
        key = (v["case"], v["model"], v["arm"])
        a = raw[key]
        require(key not in outcomes and digest(a) == v["hash"], key)
        u = a["usage"]
        cfg = plan["config"][a["model"]][a["arm"]]
        limits = (
            cfg["max_total_tokens"],
            cfg["max_cost_usd"],
            cfg["max_wall_seconds"],
            cfg["orchestration"]["allocation"]["max_model_calls"],
        )
        require(limits == (64000, 0.009, 320, 12), "limits")
        within = (
            0 <= u["tokens"] <= limits[0]
            and 0 <= u["cost"] <= limits[1]
            and 0 <= a["seconds"] <= limits[2]
            and 0 <= u["calls"] + u["failed_requests"] <= len(a["actors"]) <= limits[3]
        )
        ok = within and v["artifact"] and a["status"] == "done" and a["public"]
        require(
            ok == v["ok"] == z["ok"]
            and z["artifact"] == v["artifact"]
            and z["within"] == within,
            "endpoint",
        )
        for field in ("case", "model", "arm", "public", "stop", "domain"):
            require(a[field] == v[field] == z[field], field)
        for field in ("cost", "tokens", "calls"):
            require(u[field] == z[field], field)
        outcomes[key] = int(ok)
    for arm in arms:
        subset = [k for k in jobs if k[2] == arm]
        stats = report["arms"][arm]
        require(
            sum(outcomes[k] for k in subset) == stats["ok"]
            and len(subset) == stats["n"],
            arm,
        )
        for field in ("cost", "tokens", "calls"):
            require(
                round(sum(raw[k]["usage"][field] for k in subset), 8) == stats[field],
                field,
            )
        if arm == "recursive":
            continue
        deltas = {
            t: sum(outcomes[t, m, "recursive"] - outcomes[t, m, arm] for m in models)
            for t in plan["tasks"]
        }
        wins = sum(d > 0 for d in deltas.values())
        losses = sum(d < 0 for d in deltas.values())
        size = wins + losses
        p = min(
            1.0, sum(comb(size, j) for j in range(min(wins, losses) + 1)) * 2 / 2**size
        )
        pair = scores["paired"][arm]
        require(
            deltas == pair["task_delta"]
            and p == pair["task_sign_p"]
            and pair == report["paired"][arm],
            "paired",
        )
    return [report["arms"][arm]["ok"] for arm in arms]


if __name__ == "__main__":
    for directory, summary, size in [
        ("trial", "report.json", 36),
        ("delivery", "delivery_report.json", 18),
    ]:
        print(directory, size, audit(HERE / directory, read(HERE / summary), size))
