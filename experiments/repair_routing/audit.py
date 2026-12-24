"""Cross-check frozen answers, limits and pairing. No model or grader calls."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import run

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def demand(ok, reason):
    if not ok:
        raise ValueError(f"Inconsistent study record {reason}")


def audit():
    spec = read(ROOT / "manifest.json")
    stats = read(ROOT / "scores.json")
    schedule = [tuple(job) for block in spec["order"] for job in block]
    expected = {(c, m, a) for c in run.CASES for m in run.MODELS for a in run.ARMS}
    demand(set(schedule) == expected and len(schedule) == len(expected), "schedule")
    demand(
        {k: run.pilot.core.fingerprint(vars(c)) for k, c in run.CASES.items()}
        == spec["tasks"],
        "tasks",
    )
    demand(len(stats["rows"]) == len(expected), "matrix")
    for model in run.MODELS:
        for arm in run.ARMS:
            cfg = spec["config"][model][arm]
            demand(
                cfg == json.loads(json.dumps(run.settings(arm, model))), "configuration"
            )
            demand(
                (
                    cfg["max_total_tokens"],
                    cfg["max_wall_seconds"],
                    cfg["max_cost_usd"],
                    cfg["max_output_tokens"],
                    cfg["orchestration"]["allocation"]["max_model_calls"],
                )
                == (64000, 320, 0.009, 3000, 12),
                "caps",
            )
    analysis = run.pilot.analysis
    details = {a: Counter() for a in run.ARMS}
    actions = {a: Counter() for a in run.ARMS}
    first = {}
    for row in stats["rows"]:
        key = c, m, a = row["case"], row["model"], row["arm"]
        demand(key in expected, key)
        expected.remove(key)
        name = f"{c}-{run.MODELS.index(m)}-{a}"
        demand((ROOT / "runs" / f"{name}.started").exists(), name)
        r = read(ROOT / "runs" / f"{name}.json")
        u = r["usage"]
        demand(
            (r["case"], u["model"], r["arm"]) == key
            and run.pilot.core.fingerprint(r) == row["hash"],
            key,
        )
        demand(all(row[k] == u[k] for k in ("tokens", "cost", "calls")), key)
        within = analysis.within(r)
        demand(
            row["over_budget"] == (not within)
            and row["public"] == r["public"]
            and row["ok"]
            == bool(
                r["status"] == "done" and r["public"] and within and row["artifact"]
            ),
            key,
        )
        e = r["events"]
        choices = [v for v in e if v["kind"] == "repair-choice"]
        fb = [v for v in e if v["kind"] == "repair-feedback"]
        previews = [v for v in e if v["kind"] == "preview" and v["actor"] == "main"]
        if previews:
            first[key] = (previews[0]["digest"], row["ok"])
        if a in {"legacy", "solo"}:
            demand(not choices and not fb, key)
        if a == "cold":
            demand(
                all(
                    not any(v["general_support"].values())
                    and not any(v["support"].values())
                    for v in choices
                ),
                key,
            )
        # Compare the logged choice to the policy with public history removed.
        # The within-run repeat penalty is unchanged. No counterfactual outcome is inferred.
        seen = set()
        changed = False
        for v in choices:
            actions[a][v["action"]] += 1
            if (
                a == "recursive"
                and any(v["general_support"].values())
                and v["category"] not in seen
            ):
                changed |= v["action"] != v["cold"]
            seen.add(v["category"])
        details[a].update(
            {
                "routed": bool(choices),
                "decisions": len(choices),
                "with_public_history": any(
                    any(v["general_support"].values()) for v in choices
                ),
                "first_choice_differs": changed,
                "feedback": len(fb),
                "verified_positive": sum(v["won"] for v in fb),
                "public_but_hidden_failed": bool(r["public"] and not row["artifact"]),
                "accepted_but_incomplete": bool(row["artifact"] and not row["ok"]),
                "stopped": r["status"] != "done",
                "failed_requests": u["failed_requests"],
                "estimated_cost": bool(u["cost_estimated"]),
                "worker_calls": sum(actor != "main" for actor in r["actors"]),
                "retrievals": sum(v["kind"] == "repair-lookup" for v in e),
            }
        )
    demand(not expected, "coverage")
    with (
        patch.object(analysis, "CASES", run.CASES),
        patch.object(analysis, "ARMS", run.ARMS),
    ):
        demand(run.summary(stats["rows"]) == stats, "aggregates")
    paired = {}
    for other in run.ARMS[:-1]:
        pairs = [
            (ok, first[c, m, other][1])
            for (c, m, a), (digest, ok) in first.items()
            if a == "recursive"
            and (c, m, other) in first
            and first[c, m, other][0] == digest
        ]
        paired[other] = {
            "same_initial_draft": len(pairs),
            "wins": sum(x > y for x, y in pairs),
            "losses": sum(x < y for x, y in pairs),
        }
    return {"details": details, "actions": actions, "same_draft": paired}


if __name__ == "__main__":
    result = audit()
    run.pilot.core.freeze(ROOT / "audit.json", result)
    print(json.dumps(result, indent=2))
