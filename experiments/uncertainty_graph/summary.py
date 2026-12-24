"""Aggregate committed outcomes. No inference and no selection of runs."""

import json
from collections import Counter
from statistics import median

from .trial import ARMS, OUT, p

FOLLOW = OUT.parent / "finish/runs"


def load(folder):
    spec = p.run.load(folder / "manifest.json")
    rows = p.run.load(folder / "report.json")
    if len(rows) != len(spec["jobs"]):
        raise ValueError("Incomplete block")
    assignments = {}
    for job, row in zip(spec["jobs"], rows, strict=True):
        task, m, arm = row["job"]
        if row["job"] != job[:3] or (task, m, arm) in assignments:
            raise ValueError("Assignment drift")
        r = p.run.load(folder / f"{task}-{m}-{arm}.json")
        if p.run.fingerprint(r) != row["hash"]:
            raise ValueError("Answer drift")
        rt = r["runtime"] or {}
        events = rt.get("claims", [])
        accepted_edges = [
            e for e in rt.get("edges", []) if e["edge"] == "peer_evidence"
        ]
        assignments[task, m, arm] = dict(
            row,
            seconds=r["seconds"],
            conflicts=sum(e.get("state") == "conflict" for e in events),
            within_margin=sum(e.get("state") == "insufficient-margin" for e in events),
            finish_advisory=any(
                e.get("reason") == "finish-with-uncertainty"
                for e in rt.get("events", [])
            ),
            changed=sum(e.get("state") == "provisional" for e in events),
            conflict_on_hidden_pass=bool(row["hidden"] and "conflict" in row["states"]),
            false_done=row["done"] and not row["hidden"],
            paused_success=not row["done"] and row["hidden"],
            offered=len(accepted_edges),
            failed_requests=r["used"]["failed_requests"],
            errors=[e[1] for e in r["problems"]],
        )
    return assignments


def summarize(rows, keys):
    stats = {}
    for arm, name in enumerate(ARMS):
        sample = [r for (task, _, a), r in rows.items() if a == arm and task in keys]
        totals = {
            k: round(sum(r[k] for r in sample), 8)
            for k in (
                "solved",
                "hidden",
                "false_done",
                "done",
                "within",
                "calls",
                "tokens",
                "cost",
                "conflicts",
                "offered",
                "peers",
                "changed",
                "within_margin",
                "finish_advisory",
                "conflict_on_hidden_pass",
                "paused_success",
                "failed_requests",
            )
        }
        totals.update(
            n=len(sample),
            median_seconds=round(median(r["seconds"] for r in sample), 2),
            errors=dict(Counter(x for r in sample for x in r["errors"])),
        )
        stats[name] = totals
    for a, b in [(2, 0), (2, 1), (1, 0)]:
        diffs = [
            int(rows[t, m, a]["solved"]) - int(rows[t, m, b]["solved"])
            for (t, m, i) in rows
            if i == a and t in keys
        ]
        stats[f"{ARMS[a]} vs {ARMS[b]}"] = {
            "wins": diffs.count(1),
            "losses": diffs.count(-1),
            "ties": diffs.count(0),
        }
    return stats


def main():
    before, after = load(OUT), load(FOLLOW)
    old = {key[0] for key in before}
    all_tasks = {key[0] for key in after}
    report = {
        "first": summarize(before, old),
        "repeat": summarize(after, old),
        "additional": summarize(after, all_tasks - old),
        "second": summarize(after, all_tasks),
        "second_by_model": {
            name: summarize({k: v for k, v in after.items() if k[1] == m}, all_tasks)
            for m, name in enumerate(p.run.MODELS)
        },
    }
    dst = OUT.parent / "summary.json"
    if dst.exists():
        if p.run.load(dst) != report:
            raise ValueError("Summary drift")
    else:
        p.run.save(dst, report)
    for name in ("first", "repeat", "additional", "second"):
        print(name, json.dumps(report[name]))


if __name__ == "__main__":
    main()
