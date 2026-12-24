"""Audit both source versions and report all assignments, including provider errors."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import replay, review, transfer
from .run import BASE, ROOT, run


def summarize(folder, totals):
    scores = run.read(folder / "scores.json")
    events = Counter()
    outcomes = Counter()
    failures = []
    errors = Counter()
    methods = Counter()
    for r in scores["rows"]:
        a = r["arm"]
        raw = run.read(folder / f"{r['case']}-{run.MODELS.index(r['model'])}-{a}.json")
        if any(p[2] == 429 for p in raw["problems"]):
            errors[a + ":429"] += 1
        if any(p[1] == "OutputBudgetExceeded" for p in raw["problems"]):
            errors[a + ":truncated"] += 1
        if raw["usage"]["cost_estimated"]:
            errors[a + ":estimated"] += 1
        if r["public"] and not r["grade"]:
            outcomes[a + ":false_accept"] += 1
        if r["domain"] != "lean" and r["ok"]:
            outcomes[a + ":python"] += 1
        if not r["calls"] and r["ok"]:
            outcomes[a + ":local"] += 1
        if a != "recursive":
            continue
        if not r["ok"]:
            failures.append(
                [r["case"], run.MODELS.index(r["model"]), r["status"], r["public"]]
            )
        for e in raw["events"]:
            k = e["kind"]
            if k.startswith(("crosscheck", "stress", "information")):
                events[k] += 1
            if k == "crosscheck-replace":
                methods[e["method"] + (":pass" if r["ok"] else ":fail")] += 1
    return {
        "totals": totals,
        "errors": dict(errors),
        "outcomes": dict(outcomes),
        "comparisons": scores["comparisons"],
        "events": dict(events),
        "replacements": dict(methods),
        "failures": failures,
    }


def retrospective(current):
    decisions = run.read(
        BASE / ("review-decisions.json" if current else "decisions.json")
    )
    outcomes = run.read(BASE / ("review.json" if current else "replay.json"))
    script = review if current else replay
    source = run.core.source_hashes() if current else review.frozen()
    run.demand(decisions["source"] == run.core.fingerprint(source), "runtime")
    run.demand(
        decisions["script"] == run.core.fingerprint(Path(script.__file__).read_text()),
        "script",
    )
    run.demand(outcomes["decisions"] == run.core.fingerprint(decisions), "decisions")
    labels = {
        r["hash"]: r["grade"]
        for root in [*(p.ROOT for p in replay.PANELS), ROOT]
        for r in run.read(root / "scores.json")["rows"]
    }
    actual = {
        run.core.fingerprint(raw): (g, raw)
        for g, _, raw in review.inputs()
        if current or g == "archive"
    }
    stats = Counter()
    for row, result in zip(
        decisions["rows" if current else "numeric"], outcomes["results"], strict=True
    ):
        key = row["hash"]
        group, raw = actual.pop(key)
        run.demand(key == result["hash"] and labels[key] == result["before"], "outcome")
        run.demand(
            row.get("group", "archive") == group == result.get("group", "archive"),
            "group",
        )
        run.demand(
            row["changed"] == (row["digest"] != run.core.fingerprint(raw["answer"])),
            "replacement",
        )
        run.demand(
            row["changed"] or result["before"] == result["after"], "unexpected change"
        )
        for field in ("before", "after"):
            stats[group + ":" + field] += int(result[field])
        stats[group + ":total"] += 1
        stats[group + ":changed"] += int(row["changed"])
        stats[group + ":regressed"] += int(result["before"] and not result["after"])
        stats[group + ":fixed"] += int(result["after"] and not result["before"])
    run.demand(not actual, "missing rows")
    return dict(stats)


def report():
    prior = review.archive.information_version(run.core.source_hashes())
    with patch.object(run.core, "source_hashes", return_value=prior):
        return _report()


def _report():
    return {
        "first": summarize(ROOT, review.check()),
        "transfer": summarize(transfer.ROOT, transfer.audit()),
        "offline_first": retrospective(False),
        "offline_current": retrospective(True),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
