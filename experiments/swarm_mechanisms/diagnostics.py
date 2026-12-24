"""Audit what is sent on the first shared repair and what the integration floor protects."""

from pathlib import Path

from experiments.swarm_loops.analyze import ROOT as ARCHIVE
from experiments.swarm_loops.analyze import read, summary
from experiments.swarm_loops.run import freeze
from experiments.swarm_paper.ablation import ablate
from experiments.swarm_policy.train import fit, samples
from src.coding.budget import (
    BudgetExceeded,
    TokenBudget,
    integration_scope,
    worker_scope,
)

ROOT = Path(__file__).resolve().parent


def first_repair(row):
    events = row["events"]
    asked = [i for i, e in enumerate(events) if e["kind"] == "ask"]
    if len(asked) < 3:
        return None
    i = asked[2]
    req = events[i]
    state = events[i - 1]
    if (
        req["role"] != "repair"
        or state["kind"] != "observe"
        or len(req["targets"]) != 1
    ):
        raise ValueError("Not a single-component request")
    target = req["targets"][0]
    tests = [
        e
        for e in events[i + 1 : asked[3] if len(asked) > 3 else len(events)]
        if e["kind"] in {"verify", "reuse"}
        and e["check"] == target
        and e["bindings"][target] == req["units"].get(target)
    ]
    return {
        "target": target,
        "bytes": req["bytes"],
        "accepted": any(e["ok"] for e in tests),
        "checked": bool(tests),
        "produced": bool(req["units"]),
        "state": state,
    }


def context():
    rows = {}
    report = summary()
    for cohort in ("fresh", "development"):
        for case in report[cohort]["cases"]:
            pair = [
                read(ARCHIVE / "selection" / f"{case}-{arm}.json")
                for arm in ("broadcast", "selective")
            ]
            if pair[0]["used"][:2] != pair[1]["used"][:2]:
                raise ValueError("Unpaired initial drafts")
            a, b = map(first_repair, pair)
            if a is None and b is None:
                continue
            if (
                not a
                or not b
                or a.pop("state") != b.pop("state")
                or a["target"] != b["target"]
            ):
                raise ValueError("State mismatch")
            rows[case] = {"broadcast": a, "selective": b}
    return {
        "pairs": rows,
        "totals": {
            arm: {
                k: sum(r[arm][k] for r in rows.values())
                for k in ("bytes", "checked", "accepted", "produced")
            }
            for arm in ("broadcast", "selective")
        },
    }


def reserve_trace(cfg, main):
    """Stress the call limiter using identical virtual usage. No network or virtual agent."""
    b = TokenBudget(cfg["max_total_tokens"])
    ac = cfg["orchestration"]["allocation"]
    b.protect(object(), calls=ac["max_model_calls"], main=main, tokens=0, usd=0)

    def charge():
        with b.reserve(1000) as hold:
            hold.usage({"prompt_tokens": 700, "completion_tokens": 300})

    with integration_scope():
        for _ in range(3):
            charge()
    with worker_scope(0):
        for _ in range(12):
            try:
                charge()
            except BudgetExceeded:
                break
    tail = 0
    with integration_scope():
        for _ in range(4):
            try:
                charge()
                tail += 1
            except BudgetExceeded:
                break
    return {
        "initial": 3,
        "worker_demand": 12,
        "admitted": b.aux_calls,
        "tail_demand": 4,
        "tail": tail,
        "spent": b.spent,
        "call_limit": b.call_limit,
    }


def audit():
    config = read(ROOT / "manifest.json")["config"]["evolved"]
    trained, _ = fit(list(samples()))
    if trained != read(ROOT.parents[1] / "src/coding/swarm_portfolio.json"):
        raise ValueError("Unexpected policy")
    cv = ablate()
    if cv != read(ROOT.parent / "swarm_paper/ablation.json"):
        raise ValueError("Unreproducible ablation")
    result = {
        "context": context(),
        "reserve": {str(n): reserve_trace(config, n) for n in (1, 8)},
        "policies": trained["policies"],
        "groups": len(cv["folds"]),
        "changes": cv["different_schedules"],
        "archive_coverage": cv["means"],
    }
    print(result["context"]["totals"], result["reserve"], result["changes"])
    return result


if __name__ == "__main__":
    freeze(ROOT / "diagnostics.json", audit())
