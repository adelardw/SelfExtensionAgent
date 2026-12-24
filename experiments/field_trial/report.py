"""Audit saved trial blocks without running models or submitted code."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import analysis, run

SERIES = ("", "repeat", "repairs", "challenge", "screened")


def load(path):
    return json.loads(path.read_bytes())


def demand(condition, where):
    if not condition:
        raise ValueError(f"incomplete or inconsistent trial: {where}")


def block(name):
    folder = Path(__file__).parent / name
    raw = folder / "runs" if name in ("", "repeat") else folder
    protocol = load(folder / "manifest.json")
    rows = load(folder / "scores.json")["rows"]
    expected = set(product(protocol["tasks"], run.MODELS, run.ARMS))
    scale = {}
    if name == "repeat":
        for row in load(folder / "scale.json")["rows"]:
            key = ("calibrate", row["model"], row["arm"])
            demand(key not in scale, key)
            scale[key] = row
        demand(len(scale) == 9, name)
    if name == "screened":
        audit = load(folder / "differential.json")
        demand(
            audit["script"]
            == run.core.fingerprint((folder.parent / "differential.py").read_text()),
            name,
        )
        for row in audit["rows"]:
            key = row["case"], row["model"], row["arm"]
            demand(key not in scale and row["case"] in {"degree", "silhouette"}, key)
            scale[key] = row
        demand(len(scale) == 18, name)
    totals = {arm: Counter() for arm in run.ARMS}
    events = Counter()
    for row in rows:
        key = case, model, arm = row["case"], row["model"], row["arm"]
        demand(key in expected, key)
        expected.remove(key)
        path = raw / f"{case}-{run.MODELS.index(model)}-{arm}.json"
        record = load(path)
        usage = record["usage"]
        cfg = protocol["config"][model][arm]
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
        demand(
            run.core.fingerprint(record) == row["hash"]
            and (record["case"], usage["model"], record["arm"]) == key,
            key,
        )
        demand(usage["cost"] == row["cost"] and usage["tokens"] == row["tokens"], key)
        actors = set(record["actors"]) - {"main"}
        demand(len(actors) == row["workers"] and (arm != "solo" or not actors), key)
        valid = analysis.within(record)
        ok = bool(
            valid
            and record["public"]
            and record["status"] == "done"
            and row["artifact"]
        )
        demand(valid != row["over_budget"] and ok == row["ok"], key)
        strict = ok
        if key in scale:
            check = scale.pop(key)
            strict = bool(ok and check["scale" if name == "repeat" else "differential"])
            demand(check["original"] == ok and check["strict"] == strict, key)
        stats = totals[arm]
        stats.update(
            n=1,
            success=ok,
            strict=strict,
            artifacts=row["artifact"],
            workers=len(actors),
            delegated=bool(actors),
            over=not valid,
            tokens=usage["tokens"],
            calls=usage["calls"],
            cost=usage["cost"],
            estimated=usage["cost_estimated"],
            failed=usage["failed_requests"],
        )
        if strict:
            stats[row["domain"]] += 1
            stats[model] += 1
        if arm == "recursive":
            for event in record["events"]:
                events[event["kind"]] += 1
                if event["kind"] == "recursive-group":
                    events["nested"] += int(event["level"] > 1)
                    events["peer_diagnostic"] += int(event.get("peer", False))
    demand(not expected and not scale, name)
    for result in totals.values():
        result["cost"] = round(result["cost"], 8)
    return {"by_arm": totals, "recursive_events": events}


if __name__ == "__main__":
    print(
        json.dumps({s or "initial": block(s) for s in SERIES}, indent=2, sort_keys=True)
    )
