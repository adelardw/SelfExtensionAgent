"""Audit the recorded pilot and run the current verifier on fixed answers only."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from . import offline, run

ROOT = run.ROOT
core = run.pilot.core


def read(path):
    return json.loads(path.read_bytes())


def demand(condition, reason):
    if not condition:
        raise ValueError(reason)


def recorded():
    spec = read(ROOT / "manifest.json")
    from experiments.crosscheck.archive import before

    inventory = before(core.source_hashes())
    saved = ROOT / "pilot" / "verification.snapshot"
    inventory["src/harness/verification.py"] = sha256(saved.read_bytes()).hexdigest()
    demand(core.fingerprint(inventory) == spec["sources"], "pilot inventory")
    return inventory


def audit():
    spec = read(ROOT / "manifest.json")
    results = read(ROOT / "scores.json")
    order = [list(t) for i in range(len(run.CASES)) for t in run.jobs(i)]
    demand(order == [j for block in spec["order"] for j in block], "job order")
    demand(
        {k: core.fingerprint(vars(c)) for k, c in run.CASES.items()} == spec["tasks"],
        "tasks",
    )
    demand(not set(run.CASES) & set(run.past.CASES), "overlap")
    for model in run.MODELS:
        config = spec["config"][model]
        demand(config["legacy"]["swarm_verification"] is False, "legacy")
        demand(
            {**config["legacy"], "swarm_verification": True} == config["recursive"],
            "unequal treatment",
        )
        for arm in run.ARMS:
            demand(
                config[arm] == json.loads(json.dumps(run.settings(arm, model))),
                "configuration",
            )
    rows = results["rows"]
    demand(len(rows) == len(order) == len(set(map(tuple, order))), "incomplete matrix")
    pairs = []
    for row, job in zip(rows, order, strict=True):
        case, model, arm = job
        p = ROOT / "runs" / f"{case}-{run.MODELS.index(model)}-{arm}.json"
        d = read(p)
        demand(
            p.with_suffix(".started").is_file() and core.fingerprint(d) == row["hash"],
            "answer hash",
        )
        demand(
            [d["case"], d["usage"]["model"], d["arm"]] == job
            and [row[k] for k in ("case", "model", "arm")] == job,
            "job",
        )
        demand(row["domain"] == d["domain"] == run.CASES[case].domain, "domain")
        demand(d["public"] == row["public"], "public")
        demand(
            all(row[k] == d["usage"][k] for k in ("tokens", "calls", "cost")), "usage"
        )
        with patch.object(run.pilot.analysis, "settings", run.settings):
            within = run.pilot.analysis.within(d)
        demand(row["over_budget"] == (not within), "budget")
        demand(
            row["ok"]
            == bool(
                row["artifact"] and d["public"] and d["status"] == "done" and within
            ),
            "outcome",
        )
        if arm == "legacy":
            demand(
                not any(e["kind"].startswith("verification") for e in d["events"]),
                "intervention leak",
            )
        pairs.append((row, d))
    a = run.pilot.analysis
    with patch.object(a, "CASES", run.CASES), patch.object(a, "ARMS", run.ARMS):
        demand(run.summary(rows) == results, "paired scores")
    return pairs


async def rescore():
    # Pilot source inventory is used for scoring saved files only. No live entry point.
    demand(core.inspect()["status"] == "verified", "integrity")
    inventory = recorded()
    with (
        patch.object(core, "source_hashes", lambda: inventory),
        patch.object(sys, "argv", ["audit", "score"]),
    ):
        await run.main()


async def replay():
    demand(core.inspect()["status"] == "verified", "integrity")
    pairs = audit()
    rows = []
    for row, d in pairs:
        if not d["public"] or row["domain"] == "lean":
            continue
        c = run.CASES[row["case"]]
        outcome = await offline.assess(
            c.goal(), c.public, d["answer"], c.domain == "ml"
        )
        wins = [e for e in d["events"] if e["kind"] == "repair-feedback" and e["won"]]
        rows.append(
            dict(
                **{
                    k: row[k]
                    for k in ("case", "arm", "model", "hash", "domain", "artifact")
                },
                won=bool(wins),
                pilot_allowed=any(e["eligible"] for e in wins),
                **outcome,
            )
        )
    totals = {}
    for arm in run.ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        stats = offline.summary(subset)
        wins = [r for r in subset if r["won"]]
        for key in ("pilot_allowed", "eligible_proxy"):
            stats[key] = [
                sum(bool(r[key]) and r["artifact"] == truth for r in wins)
                for truth in (True, False)
            ]
        stats["repair_winners"] = len(wins)
        totals[arm] = stats
    print(totals)
    core.freeze(
        ROOT / "recheck.json",
        {
            "sources": core.fingerprint(core.source_hashes()),
            "scorer": core.fingerprint(Path(__file__).read_text()),
            "offline": core.fingerprint(Path(offline.__file__).read_text()),
            "totals": totals,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        asyncio.run(rescore())
    elif sys.argv[1:] == ["replay"]:
        asyncio.run(replay())
    else:
        print(len(audit()), "audited")
