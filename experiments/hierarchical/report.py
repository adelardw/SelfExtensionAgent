"""Offline audit of frozen cohorts. No network or execution of submissions."""

import json
from collections import Counter
from pathlib import Path

from . import run
from .tasks import CASES as FIRST

BASE = Path(__file__).parent


def read(file):
    return json.loads(file.read_text())


def require(test, name):
    if not test:
        raise ValueError(f"Inconsistent audit: {name}")


def cohort(name, cases, limit, version):
    folder = BASE / name
    spec = read(folder / "manifest.json")
    scores = read(folder / "scores.json")
    order = [
        [s, m, run.ARMS[(i + m + k) % 3]]
        for i, s in enumerate(cases)
        for m in range(2)
        for k in range(3)
    ]
    require(
        spec["order"] == order == [r["job"] for r in scores],
        "missing or reordered assignment",
    )
    require(
        spec["version"] == version and spec["tasks"] == run.fingerprint(cases),
        "source or case drift",
    )
    if name != "trial":
        require(
            spec["script"] == run.fingerprint(Path(run.__file__).read_text()), "driver"
        )
        require(
            spec["configs"]
            == [run.config(cases[t], run.MODELS[i], a) for t, i, a in order],
            "config drift",
        )
    rows = []
    for job, cfg, score in zip(order, spec["configs"], scores, strict=True):
        task, m, arm = job
        file = folder / ("-".join(map(str, job)) + ".json")
        d = read(file)
        u = d["usage"]
        require(
            d["job"] == job
            and file.with_suffix(".started").exists()
            and run.fingerprint(d) == score["receipt"],
            file.name,
        )
        require(u["model"] == cfg["model"] == run.MODELS[m], "model")
        require(
            cfg["swarm_hierarchy"] == ("shared" if arm == "shared" else "local")
            and cfg["swarm_edge_mask"] == (0 if arm == "silent" else 3),
            "policy",
        )
        require(
            cfg["orchestration"]["allocation"]["max_model_calls"] == limit, "call limit"
        )
        within = (
            d["owner"] + d["admitted"] <= limit
            and u["cost"] <= cfg["max_cost_usd"] == 0.018
            and u["tokens"] <= cfg["max_total_tokens"] == 96000
            and d["seconds"] <= cfg["max_wall_seconds"] == 320
        )
        done = d["status"] == "done" and not d["error"]
        require(
            within == score["within"]
            and (done and within and score["hidden"]) == score["ok"],
            "endpoint",
        )

        def events(kind, data=d):
            return [e for e in data["events"] if e["kind"] == kind]

        delivered = Counter(e["edge"] for e in events("exchange-input"))
        shapes = Counter(e["shape"] for e in events("stage-source"))
        hints = [e["hints"] for e in events("hierarchy-stage")]
        require(arm == "shared" or not any(hints), "hint leak")
        require(arm != "silent" or not delivered, "edge leak")
        selected = events("selection")
        stats = {
            "n": 1,
            "accepted": int(score["ok"]),
            "hidden": int(score["hidden"]),
            "done": int(done),
            "within": int(within),
            "calls": u["calls"],
            "admitted": d["admitted"],
            "owner": d["owner"],
            "tokens": u["tokens"],
            "usd": u["cost"],
            "failed": u["failed_requests"],
            "estimated": int(u["cost_estimated"]),
            "issues": len(d["issues"]),
            "owner_short": int(d["owner"] < 3 * len(cases[task]["modules"]) + 1),
            "stages": len(hints),
            "text_probes": len(events("stage-transport")),
            "validation_errors": sum(i[1] == "ValidationError" for i in d["issues"]),
            "truncated": sum(i[1] == "OutputBudgetExceeded" for i in d["issues"]),
            "preview_replacements": sum(
                e["replaced"] and e["passed"] > 0 for e in selected
            ),
            "waves": len(events("graph-dispatch")),
            "nested": sum(e["parent"] != "main" for e in events("graph-menu")),
            "censored": len(events("graph-censored")),
            "comparable": len(events("graph-credit")),
            "prior_menus": sum(e["inherited"] > 0 for e in events("graph-menu")),
            "hints_seen": sum(x > 0 for x in hints),
            "assemblies": len(events("hierarchy-assembly")),
            "horizontal": delivered["peer_evidence"],
            "vertical": delivered["parent_evidence"],
            "parseable": shapes["parseable"],
            "invalid": shapes["invalid"],
            "collapsed": shapes["collapsed"],
        }
        rows.append(
            {
                "job": job,
                "stats": stats,
                "hints": hints,
                "shapes": dict(shapes),
                "actions": [
                    [e["action"], e["edges"]] for e in events("graph-dispatch")
                ],
            }
        )

    def agg(subset):
        counts = Counter()
        for row in subset:
            counts.update(row["stats"])
        counts["usd"] = round(counts["usd"], 9)
        return dict(counts)

    return {
        "total": agg(rows),
        "models": {
            x: agg(r for r in rows if r["job"][1] == m)
            for m, x in enumerate(run.MODELS)
        },
        "arms": {x: agg(r for r in rows if r["job"][2] == x) for x in run.ARMS},
        "rows": rows,
    }


def report():
    gate = read(BASE / "gate" / "versions.json")
    require(read(BASE / "versions.json")["after"] == gate["before"], "version chain")
    wire = read(BASE / "wire" / "versions.json")
    require(wire["before"] == gate["after"], "transport version")
    final = read(BASE / "final" / "versions.json")
    require(final["before"] == wire["after"], "final version")
    return {
        "confirmation": cohort("confirmation", run.CASES, 25, final["after"]),
        "replay": cohort("replay", run.CASES, 25, wire["after"]),
        "trial": cohort("trial", FIRST, 16, gate["before"]),
        "transfer": cohort("transfer", run.CASES, 25, gate["after"]),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
