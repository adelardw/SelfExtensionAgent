"""Audit matched repairs, replace all ML trials, and check sensitivity to missing dependencies."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps, grade

from . import fork, ml_runtime, run, score
from .run import CASES, HERE, F, core


def read(path):
    return json.loads(path.read_text())


def load_job(root, job, initial):
    case, m, arm = job
    path = root / f"{case}-{m}-{arm}.json"
    r = read(path)
    if (
        [r["case"], r["model_index"], r["arm"]] != job
        or r["initial"] != initial[case]
        or r["usage"]["model"] != run.MODELS[m][0]
    ):
        raise ValueError("unmatched trajectory")
    if any(F(source) != key for key, source in r["candidates"].items()):
        raise ValueError("bad candidate digest")
    if any(p["candidate"] not in r["candidates"] for p in r["previews"]) or (
        r["final"] is not None and r["final"] not in r["candidates"]
    ):
        raise ValueError("missing candidate")
    return r


def load_replays(initial):
    pairs = {}
    result = []
    for m in range(2):
        spec = read(fork.ROOT / f"plan-{m}.json")
        if spec != json.loads(json.dumps(fork.plan(m))):
            raise ValueError("bad fork manifest")
        for job in spec["jobs"]:
            c, _, arm = job
            r = load_job(fork.ROOT, job, initial)
            state = read(fork.ROOT / f"{c}-{m}-{arm}.state.json")
            seed = next(k for name, k, _ in spec["seeds"] if name == c)
            first = next(p for p in r["previews"] if p["actor"] == "main")
            if (
                first
                != {"actor": "main", "after_request": 0, "candidate": seed, "ok": False}
                or state["draft"] != seed
                or state["path"] != CASES[c].target
            ):
                raise ValueError("wrong prefix")
            if state != pairs.setdefault((c, m), state):
                raise ValueError("fork mismatch")
            if (
                state["budget"]["accounted"]
                or state["budget"]["remaining"] != 48000
                or state["budget"]["call_limit"] != 6
            ):
                raise ValueError("prefix charged")
            result.append(r)
    if len(pairs) * 2 != len(result):
        raise ValueError("missing pair")
    return result


def summarize(rows, checks, replay=False):
    data = []
    for r in rows:
        with patch.object(score, "config", fork.config if replay else run.config):
            item = score.measure(r, checks)
        item["requests"] = len(r["packets"])
        item["worker_requests"] = sum(p["actor"] != "main" for p in r["packets"])
        item["truncated"] = r["usage"]["truncated_outputs"]
        item["depth"] = max((a["depth"] for a in r["agents"]), default=0)
        if replay and max(item["requests"], item["calls"]) > 6:
            item.update(accepted=False, within=False)
        if item["unknown"]:
            raise ValueError("unknown grade")
        data.append(item)
    return {
        "input": F(rows),
        "rows": data,
        "all": score.aggregate(data),
        "by_model": {
            name: score.aggregate([r for r in data if r["model"] == name])
            for name, _ in run.MODELS
        },
        "by_domain": {
            d: score.aggregate([r for r in data if r["domain"] == d])
            for d in ("swe", "ml", "lean")
        },
    }


async def evaluate(rows, deps):
    checks = {}
    with TemporaryDirectory() as tmp:
        runtime = Path(tmp).resolve()
        if deps:
            copy_deps(runtime)
        for r in rows:
            c = r["case"]
            graded = checks.setdefault(c, {})
            for key, code in r["candidates"].items():
                if key in graded:
                    continue
                g = await grade(CASES[c], code, True, runtime)
                if deps and "No module named 'sklearn'" in g["output"]:
                    raise RuntimeError("sklearn missing")
                graded[key] = {
                    "ok": g["ok"],
                    "diagnostic": g["output"][-440:],
                    "axioms": g.get("axioms"),
                }
    core.guard_text(json.dumps(checks))
    return checks


def replace_ml(original, repeats):
    index = {(r["case"], r["model_index"], r["arm"]): r for r in repeats}
    if set(index) != {tuple(job) for job in ml_runtime.ORDER} or len(index) != len(
        repeats
    ):
        raise ValueError("incomplete or duplicated ML replications")
    return [
        index[(r["case"], r["model_index"], r["arm"])] if r["domain"] == "ml" else r
        for r in original
    ]


def proof_counts(path):
    rows = read(path)
    eligible = [r for r in rows if r["original"] and not r["masked"]]
    result = {
        "eligible": len(eligible),
        "excluded": [r["name"] for r in rows if r not in eligible],
    }
    for arm in ("current", "structural"):
        if not all(
            1 <= len(r[arm]) <= 3 and not any(p for _, p in r[arm][:-1])
            for r in eligible
        ):
            raise ValueError("invalid proof trace")
        result[arm] = {
            "solved": sum(r[arm][-1][1] for r in eligible),
            "attempts": sum(len(r[arm]) for r in eligible),
        }
    for arm, other in (("current", "structural"), ("structural", "current")):
        result[arm]["only"] = [
            r["name"] for r in eligible if r[arm][-1][1] and not r[other][-1][1]
        ]
    return result


async def main():
    original = score.read_all()
    raw = read(HERE / "score.json")
    if F(original) != raw["input"]:
        raise ValueError("pilot mismatch")
    initial = {r["case"]: r["initial"] for r in original}
    replays = load_replays(initial)
    if read(ml_runtime.ROOT / "plan.json") != ml_runtime.plan():
        raise ValueError("ML mismatch")
    fresh = [load_job(ml_runtime.ROOT, j, initial) for j in ml_runtime.ORDER]
    corrected = replace_ml(original, fresh)
    checks = raw["checks"]
    replay_checks = await evaluate(replays, False)
    with_deps = await evaluate(
        [r for r in original + replays + fresh if r["domain"] == "ml"], True
    )
    changed = {
        k: [i for i, v in group.items() if v["ok"] != with_deps[k][i]["ok"]]
        for k, group in checks.items()
        if k in with_deps
    }
    result = {
        "corrected": summarize(corrected, checks | with_deps),
        "repair": summarize(replays, replay_checks, True),
        "original_ml_changed": changed,
        "repair_ml_changed": {
            k: [i for i, v in group.items() if v["ok"] != with_deps[k][i]["ok"]]
            for k, group in replay_checks.items()
            if k in with_deps
        },
        "repair_checks": replay_checks,
        "with_sklearn": with_deps,
        "proofs": [
            proof_counts(HERE / d / "lean-results.json") for d in (".", "holdout")
        ],
    }
    all_runs = original + replays + fresh
    result["observed"] = {
        "runs": len(all_runs),
        "packets": sum(len(r["packets"]) for r in all_runs),
        **{
            k: round(sum(r["usage"][k] for r in all_runs), 8)
            for k in ("cost", "tokens", "calls", "truncated_outputs")
        },
    }
    for name in ("corrected", "repair"):
        print(name, result[name]["all"])
    print(result["observed"], changed)
    path = HERE / "report.json"
    if path.exists():
        previous = read(path)
        for k in ("repair_checks", "with_sklearn"):
            for obj in [previous, result]:
                obj[k] = {
                    c: {i: v["ok"] for i, v in rows.items()}
                    for c, rows in obj[k].items()
                }
        if previous != result:
            raise ValueError("changed outcomes")
    else:
        core.freeze(path, result)


if __name__ == "__main__":
    asyncio.run(main())
