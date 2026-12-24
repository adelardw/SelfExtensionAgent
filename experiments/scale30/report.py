"""Audit all assignments and compare models within a fixed swarm configuration."""

import asyncio
import json
import sys
from collections import Counter
from statistics import median

from experiments.collective_runtime.audit import undo
from experiments.diverse_swarm.report import audit, load, require

from .run import DATA, MODELS, d, inputs, r


def compare(rows):
    by_key = {(v["case"], v["model"]): int(v["ok"]) for v in rows}
    require(len(by_key) == len(rows) == len(d.CASES) * len(MODELS), "pairs")
    delta = {c: by_key[c, MODELS[1]] - by_key[c, MODELS[0]] for c in d.CASES}
    releases, domains, blocks = Counter(), Counter(), Counter()
    for c, n in delta.items():
        releases[d.CASES[c].repo] += n
        domains[d.CASES[c].domain] += n
        blocks[c[-1]] += n
    return {
        "wins": sum(n > 0 for n in delta.values()),
        "losses": sum(n < 0 for n in delta.values()),
        "ties": sum(n == 0 for n in delta.values()),
        "release_delta": releases,
        "domain_delta": domains,
        "repeat_delta": blocks,
        "release_sign_p": r.repair.analysis.sign_test(releases.values()),
    }


def summary(pairs):
    return {
        "n": len(pairs),
        "delivered": sum(v["ok"] for v, a in pairs),
        "public": sum(v["public"] for v, a in pairs),
        "artifact": sum(v["artifact"] for v, a in pairs),
        "false_public": sum(v["public"] and not v["artifact"] for v, a in pairs),
        "over_budget": sum(v["over_budget"] for v, a in pairs),
        "estimated_cost_runs": sum(
            bool(a["usage"]["cost_estimated"]) for v, a in pairs
        ),
        "delegated": sum(v["workers"] > 0 for v, a in pairs),
        "with_edit": sum(bool(a["activity"].get("edit")) for v, a in pairs),
        "invalid_after_three_calls_without_edit": sum(
            v["stop"] == "invalid_model_output"
            and a["usage"]["calls"] == 3
            and not a["activity"].get("edit")
            for v, a in pairs
        ),
        "truncated_budget_stops": sum(
            v["stop"] == "budget_or_provider" and a["usage"]["truncated_outputs"] > 0
            for v, a in pairs
        ),
        "median_seconds": round(median(a["seconds"] for v, a in pairs), 2),
        "stops": Counter(v["stop"] or "none" for v, a in pairs),
        "problems": Counter(p[1] for v, a in pairs for p in a["problems"]),
        "endpoints": dict(
            sum((Counter(a["usage"]["endpoints_used"]) for v, a in pairs), Counter())
        ),
        "usage": {
            k: round(sum(a["usage"][k] for v, a in pairs), 9)
            for k in ("calls", "tokens", "cost", "failed_requests", "truncated_outputs")
        },
        "by_domain": {
            name: [
                sum(v["ok"] for v, a in pairs if v["domain"] == name),
                sum(v["domain"] == name for v, a in pairs),
            ]
            for name in sorted({v["domain"] for v, a in pairs})
        },
        "solved": sorted(v["case"] for v, a in pairs if v["ok"]),
    }


def report():
    audit(
        lambda h: undo(h, "continual"),
        feature="swarm_case_witness",
        events_only={"case-witness"},
        active_arms=("fixed", "recursive"),
    )
    cfg = load(DATA / "manifest.json")["config"]
    for model in MODELS:
        require(
            cfg[model]["fixed"]
            == {**cfg[model]["previous"], "swarm_case_witness": "fixed"},
            "fixed control",
        )
    for arm in d.ARMS:
        require(
            cfg[MODELS[1]][arm] == {**cfg[MODELS[0]][arm], "model": MODELS[1]},
            "model parity",
        )
    rows = load(DATA / "scores.json")["rows"]
    pairs = []
    for v in rows:
        a = load(r.repair.path_for(v["case"], v["model"], v["arm"]))
        require(a["usage"]["model"] == v["model"], "model")
        require(
            any(e["kind"] == "case-witness" for e in a["events"])
            == (v["domain"] != "lean" and v["arm"] != "previous"),
            "check exposure to public examples",
        )
        pairs.append((v, a))
    contrasts = {arm: compare([v for v in rows if v["arm"] == arm]) for arm in d.ARMS}
    primary = contrasts["recursive"]
    return {
        "primary_30b_win": primary["release_sign_p"] < 0.05
        and min(primary["domain_delta"].values()) > 0
        and min(primary["repeat_delta"].values()) > 0,
        "delta_30b_minus_9b": contrasts,
        "models": {
            model: {
                arm: summary(
                    [
                        (v, a)
                        for v, a in pairs
                        if v["model"] == model and arm in ("all", v["arm"])
                    ]
                )
                for arm in (*d.ARMS, "all")
            }
            for model in MODELS
        },
    }


if __name__ == "__main__":
    with inputs(), d.study():
        result = report()
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
