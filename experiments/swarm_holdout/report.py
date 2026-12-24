"""Audit recorded attempts against the fixed protocol. No network or execution of answers."""

import json
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

from experiments.field_trial import analysis, run

ROOT = Path(__file__).resolve().parent
PANELS = ("", "unseen", "recheck", "validation")


def read(path):
    return json.loads(path.read_bytes())


def demand(ok, key):
    if not ok:
        raise ValueError(f"Inconsistent trial {key}")


def panel(name):
    folder = ROOT / name
    raw = folder if name in {"unseen", "recheck"} else folder / "runs"
    spec = read(folder / "manifest.json")
    scores = read(folder / "scores.json")
    expected = set(product(spec["tasks"], run.MODELS, run.ARMS))
    demand(len(scores["rows"]) == len(expected), name)
    deployment = {a: Counter() for a in run.ARMS}
    events, actions, problems = Counter(), Counter(), Counter()
    groups = {}
    for row in scores["rows"]:
        key = case, model, arm = row["case"], row["model"], row["arm"]
        demand(key in expected, key)
        expected.remove(key)
        path = raw / f"{case}-{run.MODELS.index(model)}-{arm}.json"
        r = read(path)
        cfg = spec["config"][model][arm]
        demand(
            (
                cfg["max_total_tokens"],
                cfg["max_wall_seconds"],
                cfg["max_cost_usd"],
                cfg["max_output_tokens"],
                cfg["orchestration"]["allocation"]["max_model_calls"],
            )
            == (64000, 320, 0.009, 3000, 12),
            key,
        )
        u = r["usage"]
        demand(
            run.core.fingerprint(r) == row["hash"]
            and (r["case"], u["model"], r["arm"]) == key,
            key,
        )
        workers = set(r["actors"]) - {"main"}
        within = analysis.within(r)
        ok = bool(r["status"] == "done" and r["public"] and within and row["artifact"])
        demand(
            row["ok"] == ok
            and row["public"] == r["public"]
            and row["over_budget"] != within
            and row["domain"] == r["domain"]
            and row["workers"] == len(workers)
            and (arm != "solo" or not workers)
            and row["cost"] == u["cost"]
            and row["tokens"] == u["tokens"],
            key,
        )
        demand(groups.setdefault(case, row["domain"]) == row["domain"], key)
        d = deployment[arm]
        d.update(
            attempts=1,
            success=ok,
            public=r["public"],
            artifact=row["artifact"],
            over=not within,
            delegated=bool(workers),
            success_with_workers=ok and bool(workers),
            calls=u["calls"],
            tokens=u["tokens"],
            cost=u["cost"],
            estimated=bool(u["cost_estimated"]),
        )
        if ok and workers:
            # Attribute a rescue only to a successful worker whose digest was
            # selected and whose materialized file is identical to the final one.
            from hashlib import sha256

            body = r["answer"]
            if name in {"unseen", "recheck"}:
                entry = read(ROOT / "repair_digests.json")[name][path.name]
                demand(entry["record"] == row["hash"], key)
                digest = entry["file"]
            else:
                digest = sha256(body.encode()).hexdigest()
            events_raw = r["events"]
            draft_failed = any(
                e["kind"] == "preview" and e["actor"] == "main" and not e["ok"]
                for e in events_raw
            )
            won = any(
                e["kind"] == "preview"
                and e["actor"] in workers
                and e["ok"]
                and e["digest"] == digest
                for e in events_raw
            )
            selected = any(
                e["kind"] == "selection" and e["replaced"] and e["selected"] == digest
                for e in events_raw
            )
            d.update(worker_replacements=int(draft_failed and won and selected))
        if "receipt" in r:
            d.update(receipts=int(r["receipt"]))
        if ok:
            d.update([row["domain"], model])
        for _, kind, _ in r["problems"]:
            problems[kind] += 1
        if arm == "recursive":
            for e in r["events"]:
                events[e["kind"]] += 1
                if e["kind"] == "marginal":
                    actions[e["action"]] += 1
                if e["kind"] in {"probe", "challenge"}:
                    events[e["kind"] + "_unavailable"] += int(not e["available"])
                    events[e["kind"] + "_failed"] += int(bool(e["failed"]))
    demand(not expected, name)
    from types import SimpleNamespace

    with patch.object(
        analysis, "CASES", {k: SimpleNamespace(domain=d) for k, d in groups.items()}
    ):
        pairs = {a: analysis.compare(scores["rows"], a) for a in ("solo", "flat")}
    demand(pairs == scores["paired"], name)
    for d in deployment.values():
        d["cost"] = round(d["cost"], 8)
    return {
        "by_arm": deployment,
        "paired": pairs,
        "events": events,
        "actions": actions,
        "problems": problems,
    }


if __name__ == "__main__":
    stats = {key or "initial": panel(key) for key in PANELS}
    prior = read(ROOT / "results.json")
    demand({k: stats[k] for k in prior} == prior, "original panels")
    run.core.freeze(ROOT / "audit.json", stats)
    for name, p in stats.items():
        print(name)
        for arm, d in p["by_arm"].items():
            print(
                arm,
                d["success"],
                "/",
                d["attempts"],
                d["artifact"],
                d["delegated"],
                d["success_with_workers"],
                d["tokens"],
                d["cost"],
            )
