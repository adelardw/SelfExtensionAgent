"""Audit all arms and compute descriptive paired contrasts across revisions."""

import json
from collections import Counter
from contextlib import nullcontext

from experiments.branch_resume import run as second
from experiments.branch_trial import run as first
from experiments.branch_trial.report import report
from experiments.collective_runtime.audit import undo

from . import run as third


def summarize():
    arms = first.ARMS
    tally = {arm: Counter() for arm in arms}
    by_release = {arm: Counter() for arm in arms if arm != "recursive"}
    contrasts = {arm: Counter() for arm in by_release}
    rounds = {}
    for trial in (first, second, third):
        path = trial.DATA

        def inventory(h, trial=trial):
            h = undo(undo(h, "case_witness"), "hypothesis_game")
            if trial is third:
                return h
            h = undo(h, "branch_composition")
            return undo(h, "branch_resume") if trial is first else h

        with (
            trial.inputs() if trial is not first else nullcontext(),
            first.inputs(),
            first.d.study(),
        ):
            results = report(inventory)
        if json.loads((path.parent / "report.json").read_text()) != json.loads(
            json.dumps(results)
        ):
            raise ValueError("unreconciled report")
        rounds[path.parent.name] = {
            arm: stats["verified"] for arm, stats in results["arms"].items()
        }
        for arm, stats in results["arms"].items():
            counts = tally[arm]
            counts.update(
                {
                    k: stats[k]
                    for k in (
                        "verified",
                        "artifact",
                        "public",
                        "false_public",
                        "over_budget",
                        "n",
                        "delegated",
                        "estimated_cost_runs",
                    )
                }
            )
            counts.update(stats["usage"])
            counts.update(stats["domains"])
            counts.update(stats["models"])
            counts.update(stats["progress"])
            counts.update(
                {
                    k: stats["events"].get(k, 0)
                    for k in ("branch-graph", "branch-parent", "repair-composition")
                }
            )
            counts.update(stats["handoffs"])
            counts["partial_runs"] += len(stats["gain_runs"])
            counts["partial_delivered"] += sum(row[-1] for row in stats["gain_runs"])
        for arm, comp in results["comparisons"].items():
            by_release[arm].update(comp["release_delta"])
            contrasts[arm].update({k: comp[k] for k in ("wins", "losses", "ties")})
    for arm, delta in by_release.items():
        contrasts[arm]["release_sign_p"] = first.r.repair.analysis.sign_test(
            delta.values()
        )
    for arm in arms:
        tally[arm]["cost"] = round(tally[arm]["cost"], 9)
    return {
        "rounds": rounds,
        "arms": tally,
        "contrasts": contrasts,
        "by_release": by_release,
        "note": "Exploratory pooling across versions only. Use each frozen release-level comparison for the predeclared criterion.",
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True, indent=2))
