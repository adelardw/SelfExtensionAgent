"""Audit paired identities and compute blocked comparisons from saved, immutable trials."""

import json
from collections import Counter
from unittest.mock import patch

from . import field, focus, run

core, demand, read = run.core, run.demand, run.read


def replay(folder):
    data = read(folder / "scores.json")
    rows = data["rows"]
    prior = read(run.BASE / "scores.json")["rows"]
    ids = ("case", "model", "origin", "source", "before")
    demand(len(rows) == 43, "replay count")
    demand(
        [tuple(r[k] for k in ids) for r in rows]
        == [tuple(r[k] for k in ids) for r in prior],
        "unpaired drafts",
    )
    evidence = Counter()
    for r in rows:
        index = run.retry.run.MODELS.index(r["model"])
        item = read(folder / r["origin"] / f"{r['case']}-{index}-recursive.json")
        demand(core.fingerprint(item) == r["hash"], "response hash")
        demand(
            r["within"] and r["faithful"] and "main" not in item["actors"],
            "invalid replay",
        )
        comparisons = [e for e in item["events"] if e["kind"] == "crosscheck-compare"]
        demand(len(comparisons) <= 1, "duplicate comparison")
        demand(
            r["differences"]
            == (comparisons[0]["differences"] if comparisons else None),
            "comparison count",
        )
        witness = any(e["kind"] == "crosscheck-witness" for e in item["events"])
        if not r["before"]:
            evidence["wrong"] += 1
            evidence["compared_wrong"] += bool(comparisons)
            evidence["flagged_wrong"] += bool(r["differences"])
            evidence["flagged_or_runtime_wrong"] += witness or bool(r["differences"])
        else:
            evidence["flagged_correct"] += bool(r["differences"])
    return dict(data["totals"], **evidence)


def results(folder):
    rows = read(folder / "scores.json")["rows"]
    demand(
        [(r["task"], r["model"], r["arm"]) for r in rows] == list(field.jobs()),
        "paired order",
    )
    for r in rows:
        model = field.MODELS.index(r["model"])
        path = (
            folder if r["arm"] == "recursive" else field.ROOT
        ) / f"{r['task']}-{model}-{r['arm']}.json"
        data = read(path)
        demand(core.fingerprint(data) == r["hash"], "trial hash")
        demand(
            r["ok"]
            == (
                r["grade"]
                and r["within"]
                and data["status"] == "done"
                and data["public"]
            ),
            "verdict",
        )
    with patch.object(field.pilot.analysis, "CASES", field.CASES):
        paired = {
            arm: field.pilot.analysis.compare(
                [dict(row, case=row["task"]) for row in rows], arm
            )
            for arm in ("solo", "flat")
        }
    breakdown = {}
    for arm in field.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        breakdown[arm] = {
            **{
                key: round(sum(r[key] for r in group), 8)
                for key in [
                    "ok",
                    "within",
                    "public",
                    "calls",
                    "cost",
                    "tokens",
                    "seconds",
                    "workers",
                ]
            },
            **{
                label: sum(r["ok"] for r in group if r[fieldname] == label)
                for fieldname in ("model", "domain")
                for label in sorted({r[fieldname] for r in group})
            },
            "no_workers": sum(not r["workers"] for r in group),
        }
    return {"by_arm": breakdown, "vs": paired}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "replays": [replay(p) for p in (run.BASE, run.ROOT, focus.ROOT)],
                "field": results(field.ROOT),
                "final": results(field.ROOT.parent / "final"),
            },
            indent=2,
        )
    )
