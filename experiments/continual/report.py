"""Recompute paired delivery and verify exactly which history reached each fresh task."""

import json
from collections import Counter

from experiments.collective_runtime.audit import undo
from experiments.joint_swarm.report import require
from src.harness.continual import Profile

from .run import ARMS, DATA, MODELS, advance, core, d, load, manifest, r, scope, study


def report():
    cfg = load(DATA / "manifest.json")
    spec = manifest()
    spec["sources"] = core.fingerprint(undo(core.source_hashes(), "continual/wire"))
    require(cfg == json.loads(json.dumps(spec)), "manifest")
    scores = load(DATA / "scores.json")["rows"]
    order = [tuple(job) for wave in cfg["order"] for job in wave]
    require(len(scores) == len(order) == len(set(order)) == 72, "complete study")
    out = {}
    for model in MODELS:
        history = Profile(model, scope(model))
        stats = {arm: Counter() for arm in ARMS}
        matrix = {arm: {} for arm in ARMS}
        require(
            cfg["config"][model]["cold"] == cfg["config"][model]["recursive"], "parity"
        )
        for (case, m, arm), v in zip(order, scores, strict=True):
            if m != model:
                continue
            path = r.repair.path_for(case, m, arm)
            rec = load(path)
            require(
                path.with_suffix(".started").exists()
                and core.fingerprint(rec) == v["hash"],
                "receipt",
            )
            require(
                all(
                    (x["case"], x["model"], x["arm"]) == (case, model, arm)
                    for x in (v, rec)
                ),
                "identity",
            )
            require(rec["usage"]["model"] == m, "model")
            within = r.repair.analysis.within(rec)
            ok = bool(
                within and rec["status"] == "done" and rec["public"] and v["artifact"]
            )
            require(v["ok"] == ok and v["over_budget"] != within, "endpoint")
            events = rec["events"]
            starts = [e for e in events if e["kind"] == "profile-input"]
            expected = history.rows if arm == "recursive" else []
            if arm != "base" and events:
                require(
                    starts
                    == [
                        {
                            "kind": "profile-input",
                            "n": len(expected),
                            "digest": core.fingerprint(expected),
                        }
                    ],
                    "history",
                )
            else:
                require(not starts, "control")
            if arm == "recursive":
                advance(history, rec)
            a = stats[arm]
            a["n"] += 1
            a["passed"] += ok
            a["pass_" + d.CASES[case].domain] += ok
            a["false_public"] += rec["public"] and not v["artifact"]
            a["over_budget"] += not within
            a["has_history"] += bool(starts and starts[0]["n"])
            a["has_preview"] += any(e["kind"] == "preview" for e in events)
            a["has_choice"] += any(e["kind"] == "profile-choice" for e in events)
            a["changed_format"] += any(
                e["kind"] == "profile-choice" and e["default"] != e["selected"]
                for e in events
            )
            a["offered_links"] += sum(
                e["kind"] == "recursive-lattice" and bool(e["offered"]) for e in events
            )
            a["selected_links"] += sum(
                e["kind"] == "recursive-lattice" and bool(e["selected"]) for e in events
            )
            for k in ("cost", "tokens", "calls", "failed_requests"):
                a[k] += rec["usage"][k]
            matrix[arm][case] = int(ok)
        for group in stats.values():
            group["cost"] = round(group["cost"], 9)
        out[model] = {"counts": stats, "cases": matrix, "delta": {}}
        for a, b in (("recursive", "cold"), ("cold", "base"), ("recursive", "base")):
            changes = [matrix[a][case] - matrix[b][case] for case in d.CASES]
            out[model]["delta"][a + "-" + b] = {
                "after10": sum(changes[:10]),
                "after12": sum(changes),
                "wins": changes.count(1),
                "losses": changes.count(-1),
            }
    return out


if __name__ == "__main__":
    with study():
        print(json.dumps(report(), sort_keys=True, indent=2))
