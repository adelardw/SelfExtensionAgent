"""Reconstruct the final comparisons and resource ledger from saved receipts only."""

import json
from collections import Counter

from . import report, run, score
from .run import HERE, F, core


def data(root):
    return [
        report.read(path)
        for path in sorted(root.glob("*-?-*.json"))
        if not path.name.endswith(".state.json")
    ]


def audit():
    pilot = report.read(HERE / "report.json")
    original = [report.read(run.name_for(*job)) for job in run.jobs()]
    if F(original) != report.read(HERE / "score.json")["input"]:
        raise ValueError("pilot")
    new = data(HERE / "ml")
    corrected = report.replace_ml(original, new)
    checks = report.read(HERE / "score.json")["checks"] | pilot["with_sklearn"]
    if report.summarize(corrected, checks) != pilot["corrected"]:
        raise ValueError("corrected")
    forks = data(HERE / "forks")
    updated = data(HERE / "ml-forks")
    restored = [r for r in forks if r["domain"] != "ml"] + updated
    paired = report.read(HERE / "ml-forks/score.json")
    index = {(r["case"], r["model_index"], r["arm"]): r for r in restored}
    ordered = [
        index[
            r["case"],
            next(i for i, (name, _) in enumerate(run.MODELS) if name == r["model"]),
            r["arm"],
        ]
        for r in paired["rows"]
    ]
    if (
        len(ordered) != len(index)
        or report.summarize(ordered, paired["checks"], True)["all"] != paired["all"]
        or F(ordered) != paired["input"]
    ):
        raise ValueError("repairs")
    probes = report.read(HERE / "witness/score.json")
    witnesses = [
        (int(d.name), r)
        for d in sorted((HERE / "witness").iterdir())
        if d.is_dir() and d.name.isdigit()
        for r in data(d)
    ]
    if F(witnesses) != probes["input"] or probes["all"] != score.aggregate(
        probes["rows"]
    ):
        raise ValueError("witness")
    all_runs = original + new + forks + updated + [r for _, r in witnesses]
    if any(r["peak"] > 1 for r in all_runs):
        raise ValueError("concurrency")
    proofs = []
    for group in (
        ("lean-results.json", "namespaces/lean-results.json"),
        ("holdout/lean-results.json",),
    ):
        rows = [
            r
            for path in group
            for r in report.read(HERE / path)
            if r["original"] and not r["masked"]
        ]
        if len({r["name"] for r in rows}) != len(rows):
            raise ValueError("duplicate theorem")
        proofs.append(
            {
                "n": len(rows),
                "modules": len({r["module"] for r in rows}),
                "results": dict(
                    Counter(
                        "both"
                        if r["current"][-1][1] and r["structural"][-1][1]
                        else "structural"
                        if r["structural"][-1][1]
                        else "current"
                        if r["current"][-1][1]
                        else "neither"
                        for r in rows
                    )
                ),
                "attempts": {
                    a: sum(len(r[a]) for r in rows) for a in ("current", "structural")
                },
            }
        )
    return {
        "runs": len(all_runs),
        "requests": sum(len(r["packets"]) for r in all_runs),
        "runs_with_estimated_cost": sum(
            bool(r["usage"]["cost_estimated"]) for r in all_runs
        ),
        "usage": {
            k: round(sum(r["usage"][k] for r in all_runs), 8)
            for k in ("cost", "tokens", "calls", "truncated_outputs")
        },
        "scope": "All saved paid trajectories including superseded ML trials. Excludes the discarded preflight and unreported provider usage.",
        "comparisons": {
            "corrected": pilot["corrected"]["all"],
            "repair": paired["all"],
            "witness": probes["all"],
        },
        "diagnostics": {
            "candidates": len(
                {(r["case"], k) for r in corrected for k in r["candidates"]}
            ),
            "max_depth": max(a["depth"] for r in corrected for a in r["agents"]),
            "peer_packets": sum(
                p["peer_evidence"] for r in corrected for p in r["packets"]
            ),
            "truncations": sum(r["usage"]["truncated_outputs"] for r in corrected),
            "without_file": sum(not r["final"] for r in corrected),
        },
        "compiler": proofs,
    }


if __name__ == "__main__":
    result = audit()
    core.freeze(HERE / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "comparisons"}, indent=2))
