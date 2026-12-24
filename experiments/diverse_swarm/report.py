"""Offline audit of the two frozen trials. No model calls or generated code execution."""

import json
from collections import Counter

from experiments.collective_runtime.audit import diverse_version, followup_version
from experiments.joint_swarm.report import load, require

from . import run as d


def audit(inventory, *, feature="swarm_diversity", events_only=None, active_arms=("recursive",)):
    r = d.r
    core = r.field.core
    frozen = load(d.DATA / "manifest.json")
    expected = d.manifest()
    expected["sources"] = core.fingerprint(inventory(core.source_hashes()))
    require(frozen == json.loads(json.dumps(expected)), "manifest")
    for arms in frozen["config"].values():
        ref = arms["previous"]
        require(
            not ref[feature] and arms["recursive"] == {**ref, feature: True},
            "control",
        )
        for cfg in arms.values():
            require(
                (
                    cfg["max_total_tokens"],
                    cfg["max_cost_usd"],
                    cfg["max_wall_seconds"],
                    cfg["orchestration"]["allocation"]["max_model_calls"],
                )
                == (64000, 0.009, 320, 12),
                "limits",
            )
    scores = load(d.DATA / "scores.json")
    jobs = [tuple(j) for block in frozen["order"] for j in block]
    rows = scores["rows"]
    require(
        len(jobs)
        == len(set(jobs))
        == len(rows)
        == len(d.CASES) * len(d.ARMS) * len(d.MODELS),
        "schedule",
    )
    files = {r.repair.path_for(*j) for j in jobs}
    require(
        files == set(d.DATA.glob("*-*.json"))
        and {p.with_suffix(".started") for p in files} == set(d.DATA.glob("*.started")),
        "receipts",
    )
    grouped = {arm: [] for arm in d.ARMS}
    for key, v in zip(jobs, rows, strict=True):
        path = r.repair.path_for(*key)
        a = load(path)
        case, _model, arm = key
        require(
            all(tuple(x[k] for k in ("case", "model", "arm")) == key for x in (a, v)),
            path.name,
        )
        require(v["hash"] == core.fingerprint(a), "hash")
        within = r.repair.analysis.within(a)
        require(
            v["over_budget"] == (not within)
            and v["public"] == a["public"]
            and v["tokens"] == a["usage"]["tokens"]
            and v["cost"] == a["usage"]["cost"]
            and v["domain"] == d.CASES[case].domain
            and v["stop"] == a["stop"]
            and v["workers"] == len(set(a["actors"]) - {"main"}),
            "accounting",
        )
        require(
            v["ok"]
            == (v["artifact"] and a["status"] == "done" and a["public"] and within),
            "endpoint",
        )
        require(
            arm in active_arms
            or not any(
                e["kind"]
                in (events_only or {"diverse-plan", "diverse-checks", "repair-tactic"})
                for e in a["events"]
            ),
            "contamination",
        )
        grouped[arm].append((a, v))

    stats = {}
    for arm, pairs in grouped.items():
        events = [e for a, v in pairs for e in a["events"]]
        plans = [e for e in events if e["kind"] == "diverse-plan"]
        checks = [e for e in events if e["kind"] == "diverse-checks"]
        tactics = [e for e in events if e["kind"] == "repair-tactic"]
        stats[arm] = {
            "n": len(pairs),
            "public": sum(v["public"] for a, v in pairs),
            "verified": sum(v["ok"] for a, v in pairs),
            "solved": [[v["case"], v["model"]] for a, v in pairs if v["ok"]],
            "false_public": sum(v["public"] and not v["artifact"] for a, v in pairs),
            "delegated": sum(v["workers"] > 0 for a, v in pairs),
            "over_budget": sum(v["over_budget"] for a, v in pairs),
            "with_plan": sum(
                any(e["kind"] == "diverse-plan" for e in a["events"]) for a, v in pairs
            ),
            "methods": Counter(e["method"] for e in plans),
            "formats": Counter(e["representation"] for e in plans),
            "changed_check_order": sum(e["changed"] for e in checks),
            "multi_check_plans": sum(e["count"] > 1 for e in checks),
            "tactic_previews": len(tactics),
            "tactic_successes": sum(e["passed"] for e in tactics),
            "stops": Counter(v["stop"] or "none" for a, v in pairs),
            "estimated_cost_runs": sum(
                bool(a["usage"]["cost_estimated"]) for a, _ in pairs
            ),
            "usage": {
                k: round(sum(a["usage"][k] for a, v in pairs), 9)
                for k in (
                    "calls",
                    "tokens",
                    "cost",
                    "failed_requests",
                    "truncated_outputs",
                )
            },
        }
    comparisons = {}
    for other in d.ARMS[:2]:
        comparison = r.repair.analysis.compare(rows, other)
        require(comparison == scores["paired"][other], "pairing")
        delta = Counter()
        for case, n in comparison["task_delta"].items():
            delta[d.CASES[case].repo] += n
        p = r.repair.analysis.sign_test(delta.values())
        comparisons[other] = {
            **comparison,
            "release_delta": delta,
            "release_sign_p": p,
            "met": p < 0.025
            and min(comparison["domain_delta"].values()) > 0
            and min(comparison["model_delta"].values()) > 0,
        }
    return {"arms": stats, "comparisons": comparisons}


def report():
    from experiments.diverse_followup import run as follow

    with d.study():
        initial = audit(diverse_version)
    with follow.inputs(), d.study():
        second = audit(followup_version)
    return {"initial": initial, "followup": second}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
