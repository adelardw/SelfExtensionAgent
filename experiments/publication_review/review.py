"""Offline cross-check. Read saved grades, never import model code or project modules."""

import json
from hashlib import sha256
from itertools import product
from math import comb, isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "qwen/qwen3.5-9b",
    "ibm-granite/granite-4.2-8b",
    "mistralai/ministral-3b-2512",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent archive: {label}")


def read(path):
    return json.loads(path.read_bytes())


def extract(transfer):
    folder = ROOT / ("swarm_paper" if transfer else "swarm_holdout")
    manifest = read(folder / "manifest.json")
    scores = read(folder / "scores.json")
    if transfer:
        arms = ("solo", "flat", "adaptive", "evolved")
        expected = set(product(range(2), manifest["projects"], arms))
        jobs = manifest["plan"]
        hashes = read(folder / "summary.json")["sha256"]
        for path in [
            folder / "manifest.json",
            folder / "scores.json",
            *(folder / "runs").glob("*.json"),
        ]:
            require(
                sha256(path.read_bytes()).hexdigest() == hashes[path.name], path.name
            )
    else:
        arms = ("solo", "flat", "recursive")
        expected = set(product(manifest["tasks"], MODELS, arms))
        jobs = [job for block in manifest["order"] for job in block]
        scores = scores["rows"]
    require(len(expected) == (72 if transfer else 81), "sample size")
    require(set(map(tuple, jobs)) == expected and len(jobs) == len(expected), "plan")
    rows = []
    for score in scores:
        if transfer:
            rep, task, arm = key = tuple(score["job"])
            model = MODELS[0]
            filename = f"{rep}-{task}-{arm}.json"
            cfg = manifest["config"][arm]
        else:
            task, model, arm = key = (score["case"], score["model"], score["arm"])
            filename = f"{task}-{MODELS.index(model)}-{arm}.json"
            cfg = manifest["config"][model][arm]
        expected.remove(key)
        row = read(folder / "runs" / filename)
        u = row["usage"]
        require((row["case"], row["arm"], u["model"]) == (task, arm, model), key)
        if transfer:
            require(
                row["rep"] == rep
                and row["sha"]
                == score["sha"]
                == sha256(row["source"].encode()).hexdigest(),
                key,
            )
            admitted = row["admitted"]
            delegated = any(e["kind"] == "branch" for e in row["trace"])
        else:
            encoded = json.dumps(row, separators=(",", ":"), sort_keys=True)
            require(sha256(encoded.encode()).hexdigest() == score["hash"], key)
            admitted = len(row["actors"])
            delegated = bool(set(row["actors"]) - {"main"})
        limits = (
            cfg["orchestration"]["allocation"]["max_model_calls"],
            cfg["max_total_tokens"],
            cfg["max_wall_seconds"],
            cfg["max_cost_usd"],
        )
        require(
            limits
            == ((16, 64000, 420, 0.009) if transfer else (12, 64000, 320, 0.009)),
            key,
        )
        usage = (admitted, u["tokens"], row["seconds"], u["cost"])
        require(all(0 <= x <= y for x, y in zip(usage, limits)), key)
        require(0 <= u["calls"] + u["failed_requests"] <= admitted, key)
        public = row["status"] == "done" and row["public"]
        strict = public and score["accepted" if transfer else "artifact"]
        require(strict == score["passed" if transfer else "ok"], key)
        rows.append(
            {
                "task": task,
                "arm": arm,
                "domain": row["domain"],
                "public": public,
                "strict": strict,
                "calls": u["calls"],
                "admitted": admitted,
                "tokens": u["tokens"],
                "usd_e9": round(u["cost"] * 10**9),
                "estimated": int(bool(u["cost_estimated"])),
                "delegated": delegated,
                "delegated_success": delegated and strict,
            }
        )
    require(not expected, "missing trials")
    return rows, arms


def compare(rows, target, base, transfer):
    delta = {}
    for r in rows:
        k = r["task"]
        d = (r["arm"] == target) - (r["arm"] == base)
        delta[k] = delta.get(k, 0) + d * r["strict"]
    wins = sum(d > 0 for d in delta.values())
    losses = sum(d < 0 for d in delta.values())
    n = wins + losses
    threshold = wins if transfer else max(wins, losses)
    scale = (1 if transfer else 2) / 2**n
    p = min(1.0, scale * sum(comb(n, j) for j in range(threshold, n + 1)))
    leave_out = [sum(delta.values()) - d for d in delta.values()]
    return {
        "task_delta": delta,
        "wins": wins,
        "ties": len(delta) - n,
        "losses": losses,
        "p": p,
        "smallest_p_given_ties": min(1.0, scale),
        "omit_one_task_margin_range": [min(leave_out), max(leave_out)],
    }


def panel(transfer):
    rows, arms = extract(transfer)
    totals = {}
    for arm in arms:
        sample = [r for r in rows if r["arm"] == arm]
        totals[arm] = {
            k: sum(r[k] for r in sample)
            for k in sample[0]
            if k not in ("task", "arm", "domain")
        }
        totals[arm]["attempts"] = len(sample)
        totals[arm]["strict_by_domain"] = {
            d: sum(r["strict"] for r in sample if r["domain"] == d)
            for d in sorted({r["domain"] for r in sample})
        }
    contrasts = {a: compare(rows, arms[-1], a, transfer) for a in arms[:-1]}
    if transfer:
        adjusted = 0.0
        for i, c in enumerate(sorted(contrasts.values(), key=lambda c: c["p"])):
            adjusted = min(1.0, max(adjusted, (len(contrasts) - i) * c["p"]))
            c["p_holm"] = adjusted
    return {"totals": totals, "target": arms[-1], "versus": contrasts}


def replay():
    samples = read(ROOT / "swarm_policy/training.json")["samples"]
    saved = read(ROOT / "swarm_paper/ablation.json")
    groups = {tuple(s["group"]) for s in samples}
    require(len(samples) == 32 and len(groups) == 11, "training set")
    summary = {}
    for fold in saved["folds"]:
        group = tuple(fold["group"])
        groups.remove(group)
        subset = [s for s in samples if tuple(s["group"]) == group]
        for name, waves in fold["schedules"].items():
            values = []
            for s in subset:
                workers = size = rounds = hit = 0
                for wave in waves:
                    workers += len(wave)
                    rounds += 1
                    size += sum(s["bytes"][role] for role in wave)
                    if set(wave).intersection(s["hits"]):
                        hit = 1
                        break
                values.append(
                    {
                        "workers": workers,
                        "context_bytes": size,
                        "rounds": rounds,
                        "hit": hit,
                        "utility": hit
                        - 0.028 * rounds
                        - 0.036 * workers
                        - size / 250000,
                    }
                )
            metrics = {k: mean(v[k] for v in values) for k in values[0]}
            for k, v in metrics.items():
                require(
                    isclose(v, fold["heldout"][name][k], abs_tol=1e-12),
                    (name, group, k),
                )
            summary.setdefault(name, []).append(metrics)
    require(not groups, "missing folds")
    return {
        name: {
            "means": {k: mean(m[k] for m in metrics) for k in metrics[0]},
            "changed_vs_evolved": sum(
                f["schedules"][name] != f["schedules"]["evolved"]
                for f in saved["folds"]
            ),
        }
        for name, metrics in summary.items()
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "transfer": panel(True),
                "holdout_primary": panel(False),
                "replay": replay(),
            },
            indent=2,
            sort_keys=True,
        )
    )
