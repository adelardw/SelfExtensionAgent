"""Reconcile all receipts before computing clustered contrasts."""

import asyncio
import json
import sys
from collections import Counter
from itertools import product

from experiments.collective_runtime.audit import undo
from experiments.diverse_swarm.report import audit, load, require

from .run import ARMS, CASES, DATA, d, inputs, r


def summary(rows):
    return {
        "n": len(rows),
        "verified": sum(x["ok"] for x in rows),
        "artifact": sum(x["artifact"] for x in rows),
        "public_misses": sum(x["public"] and not x["artifact"] for x in rows),
        "model": Counter(x["model"] for x in rows if x["ok"]),
        "domain": Counter(x["domain"] for x in rows if x["ok"]),
        "block": Counter(x["case"][-1] for x in rows if x["ok"]),
        "cost": round(sum(x["cost"] for x in rows), 9),
        "tokens": sum(x["tokens"] for x in rows),
        "stop": Counter(x["stop"] for x in rows),
    }


def compare(rows, other):
    lookup = {(v["case"], v["model"], v["arm"]): int(v["ok"]) for v in rows}
    pairs = {
        (name, model): lookup[name, model, "recursive"] - lookup[name, model, other]
        for name, c in CASES.items()
        if c.domain != "lean"
        for model in d.MODELS
    }
    group = Counter()
    for (name, _), delta in pairs.items():
        group[CASES[name].repo] += delta
    p = r.repair.analysis.sign_test(group.values())
    strata = {
        "block": {
            i: sum(v for (k, _), v in pairs.items() if k.endswith(i))
            for i in ("0", "1")
        },
        "domain": {
            i: sum(v for (k, _), v in pairs.items() if CASES[k].domain == i)
            for i in ("swe", "ml")
        },
        "model": {i: sum(v for (_, m), v in pairs.items() if m == i) for i in d.MODELS},
    }
    return {
        "wins": sum(x > 0 for x in pairs.values()),
        "ties": sum(x == 0 for x in pairs.values()),
        "losses": sum(x < 0 for x in pairs.values()),
        "release_delta": group,
        "release_sign_p": p,
        "strata": strata,
        "leave_one_release_out_delta": [
            sum(group.values()) - v for v in group.values()
        ],
        "met": p < 0.025 and all(min(s.values()) > 0 for s in strata.values()),
    }


def report():
    audited = audit(
        lambda h: undo(h, "subject_repair"),
        feature="swarm_case_witness",
        events_only={"case-witness"},
        active_arms=("fixed", "recursive"),
    )
    rows = load(DATA / "scores.json")["rows"]
    for cfg in load(DATA / "manifest.json")["config"].values():
        require(
            cfg["fixed"] == {**cfg["previous"], "swarm_case_witness": "fixed"},
            "fixed control",
        )
    comparisons = {a: compare(rows, a) for a in ARMS[:2]}
    result = {
        "comparisons": comparisons,
        "met": all(p["met"] for p in comparisons.values()),
        "arms": {},
    }
    for arm in ARMS:
        group = [v for v in rows if v["arm"] == arm]
        stats = audited["arms"][arm]
        events = Counter()
        activity = Counter()
        gate = Counter()
        repeats = {}
        for item in group:
            run = load(r.repair.path_for(item["case"], item["model"], arm))
            ev = run["events"]
            witness = [e for e in ev if e["kind"] == "case-witness"]
            require(
                not witness or (arm != "previous" and item["domain"] != "lean"),
                "contamination",
            )
            require(all(1 <= e["count"] <= 2 for e in witness), "packet")
            events.update(e["role"] for e in witness)
            activity.update(run["activity"])
            gate["selected"] += bool(witness)
            gate["body"] += any(e["kind"] == "body-proposal" for e in ev)
            gate["recovered"] += any(e["kind"] == "recovery-result" for e in ev)
            gate["paired"] += any(
                e["kind"] == "recovery-result" and e["action"] == "pair" for e in ev
            )
            repeats[item["case"][:-1], item["model"], item["case"][-1]] = item["ok"]
        gate["repeat_flips"] = sum(
            repeats[c, m, "0"] != repeats[c, m, "1"]
            for c, m in product({v["case"][:-1] for v in group}, d.MODELS)
        )
        result["arms"][arm] = {
            "all": summary(group),
            "python": summary([v for v in group if v["domain"] != "lean"]),
            "lean": summary([v for v in group if v["domain"] == "lean"]),
            "activity": activity,
            "witness_roles": events,
            "gates": gate,
            **{
                k: stats[k]
                for k in ("usage", "over_budget", "estimated_cost_runs", "delegated")
            },
        }
    return result


if __name__ == "__main__":
    with inputs(), d.study():
        result = report()
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
