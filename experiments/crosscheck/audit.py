"""Reconcile trial logs and independently grade all saved pre-intervention files."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps, grade
from experiments.verification.audit import demand, read

from . import run

ROOT = run.ROOT
core = run.pilot.core


def audit():
    spec = read(ROOT / "manifest.json")
    scores = read(ROOT / "scores.json")
    jobs = [j for i in range(len(run.CASES)) for j in run.jobs(i)]
    demand(
        spec["order"]
        == [[list(j) for j in run.jobs(i)] for i in range(len(run.CASES))],
        "order",
    )
    demand(
        {k: core.fingerprint(vars(c)) for k, c in run.CASES.items()} == spec["tasks"],
        "task drift",
    )
    for model in run.MODELS:
        config = spec["config"][model]
        demand(config["legacy"]["swarm_crosscheck"] is False, "baseline")
        demand(
            {**config["legacy"], "swarm_crosscheck": True} == config["recursive"],
            "unequal caps",
        )
        for arm in run.ARMS:
            demand(
                config[arm] == json.loads(json.dumps(run.settings(arm, model))),
                "configuration",
            )
    demand(len(scores["rows"]) == len(jobs) == len(set(jobs)), "incomplete matrix")
    pairs = []
    expected = set()
    a = run.pilot.analysis
    with (
        patch.object(a, "settings", run.settings),
        patch.object(a, "CASES", run.CASES),
        patch.object(a, "ARMS", run.ARMS),
    ):
        for job, row in zip(jobs, scores["rows"], strict=True):
            c, m, arm = job
            demand((row["case"], row["model"], row["arm"]) == job, "identity")
            file = ROOT / "runs" / f"{c}-{run.MODELS.index(m)}-{arm}.json"
            d = read(file)
            demand(
                file.with_suffix(".started").exists()
                and core.fingerprint(d) == row["hash"],
                "trial hash",
            )
            demand((d["case"], d["usage"]["model"], d["arm"]) == job, "trial identity")
            demand(d["domain"] == run.CASES[c].domain == row["domain"], "domain")
            demand(
                all(d["usage"][key] == row[key] for key in ("tokens", "calls", "cost")),
                "usage",
            )
            demand(
                d["seconds"] == row["seconds"]
                and a.within(d) == (not row["over_budget"]),
                "budget",
            )
            demand(
                row["public"] == d["public"]
                and row["ok"]
                == bool(
                    d["public"]
                    and row["artifact"]
                    and d["status"] == "done"
                    and a.within(d)
                ),
                "outcome",
            )
            ev = d["events"]
            demand(row["events"] == dict(Counter(e["kind"] for e in ev)), "events")
            p = ROOT / "incumbents" / file.name
            if arm == "legacy":
                demand(
                    not p.exists()
                    and not any(e["kind"].startswith("crosscheck") for e in ev),
                    "leak",
                )
            if p.exists():
                expected.add(p.name)
                prev = read(p)
                sha = prev["hash"]
                demand(
                    sha == run.crosscheck.fingerprint(prev["source"]), "original hash"
                )
                demand(
                    any(
                        e["kind"] == "preview" and e["digest"] == sha and e["ok"]
                        for e in ev
                    ),
                    "missing public check",
                )
                changes = [e for e in ev if e["kind"] == "crosscheck-replace"]
                selections = [e["selected"] for e in ev if e["kind"] == "selection"]
                demand(len(changes) <= 1 and len(selections) == 1, "repeated decision")
                if changes:
                    demand(
                        changes[0]["source"] == sha
                        and changes[0]["replacement"] == selections[0],
                        "replacement",
                    )
                else:
                    demand(selections[0] == sha, "lost incumbent")
                pairs.append((p, row, d))
            else:
                demand(
                    not any(e["kind"] == "crosscheck-plan" for e in ev),
                    "missing incumbent",
                )
        demand(run.summary(scores["rows"]) == scores, "paired scores")
    demand(
        expected == {p.name for p in (ROOT / "incumbents").glob("*.json")},
        "extra incumbent",
    )
    return pairs


async def replay():
    demand(core.inspect()["status"] == "verified", "integrity")
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for p, row, trial in audit():
            prior = read(p)
            case = run.CASES[row["case"]]
            result = await grade(case, prior["source"], True, runtime)
            events = trial["events"]
            obs = next((e for e in events if e["kind"] == "crosscheck-compare"), {})
            selected = next(e["selected"] for e in events if e["kind"] == "selection")
            rows.append(
                {
                    "case": row["case"],
                    "model": row["model"],
                    "original": prior["hash"],
                    "before": bool(result["ok"]),
                    "after": row["artifact"],
                    "changed": prior["hash"] != selected,
                    "delivered": selected
                    == run.crosscheck.fingerprint(trial["answer"]),
                    "differences": obs.get("differences"),
                    "branches": sum(
                        e["kind"] == "branch" and "example_inputs" in e["channels"]
                        for e in events
                    ),
                }
            )
    stats = {
        "evaluated": len(rows),
        "before": sum(r["before"] for r in rows),
        "after": sum(r["after"] for r in rows),
        "changed": sum(r["changed"] for r in rows),
        "delivered": sum(r["delivered"] for r in rows),
        "comparisons": sum(r["differences"] is not None for r in rows),
        "conflicts": sum(bool(r["differences"]) for r in rows),
        "branches": sum(r["branches"] for r in rows),
    }
    print(stats)
    core.freeze(
        ROOT / "replay.json",
        {
            "rows": rows,
            "totals": stats,
            "script": core.fingerprint(Path(__file__).read_text()),
        },
    )


if __name__ == "__main__":
    asyncio.run(replay())
