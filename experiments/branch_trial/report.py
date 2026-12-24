"""Reconcile the frozen budget, case order, held-out grades and event counts."""

import asyncio
import json
import sys
from collections import Counter

from experiments.diverse_swarm.report import audit, load, require

from .run import d, inputs


def report(inventory=None):
    from experiments.collective_runtime.audit import undo

    if inventory is None:

        def inventory(h):
            return undo(
                undo(undo(undo(h, "case_witness"), "hypothesis_game"), "branch_composition"), "branch_resume"
            )

    r = d.r
    result = audit(
        inventory,
        feature="swarm_branch_archive",
        events_only={"branch-progress", "branch-parent", "branch-graph"},
    )
    frozen = load(d.DATA / "manifest.json")
    for group in frozen["config"].values():
        require(
            group["opaque"] == {**group["previous"], "case_feedback": False},
            "resolution control",
        )
    rows = load(d.DATA / "scores.json")["rows"]
    for arm, stats in result["arms"].items():
        group = [v for v in rows if v["arm"] == arm]
        stats["domains"] = {
            domain: sum(v["ok"] for v in group if v["domain"] == domain)
            for domain in ("swe", "ml", "lean")
        }
        stats["models"] = {
            m: sum(v["ok"] for v in group if v["model"] == m) for m in d.MODELS
        }
        stats["artifact"] = sum(v["artifact"] for v in group)
        stats["events"] = counts = Counter()
        stats["comparisons"] = outcomes = Counter()
        stats["progress"] = progress = Counter()
        stats["gain_runs"] = []
        stats["handoffs"] = handoffs = Counter()
        for v in group:
            run = load(r.repair.path_for(v["case"], v["model"], arm))
            events = run["events"]
            counts.update(e["kind"] for e in events)
            outcomes.update(e["outcome"] for e in events if e["kind"] == "repair-delta")
            gains = [e["outcome"] for e in events if e["kind"] == "branch-progress"]
            progress.update(gains)
            if "fewer_failures" in gains:
                stats["gain_runs"].append([v["case"], v["model"], v["ok"]])
            handoffs.update(e["edge"] for e in events if e["kind"] == "exchange-input")
    result["comparisons"] = {}
    for arm in d.ARMS:
        if arm == "recursive":
            continue
        paired = r.repair.analysis.compare(rows, arm)
        release = Counter()
        for key, value in paired["task_delta"].items():
            release[d.CASES[key].repo] += value
        p = r.repair.analysis.sign_test(release.values())
        paired.update(
            release_delta=release,
            release_sign_p=p,
            met=p < 0.05 / 3
            and min(paired["domain_delta"].values()) > 0
            and min(paired["model_delta"].values()) > 0,
        )
        result["comparisons"][arm] = paired
    result["met"] = all(v["met"] for v in result["comparisons"].values())
    return result


if __name__ == "__main__":
    with inputs(), d.study():
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(json.dumps(report(), indent=2, sort_keys=True))
