"""Audit closed receipts and report old diagnostic and fresh tasks separately."""

import hashlib
import json
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime.audit import failure_feedback_version, version
from experiments.external_plus import report as old
from experiments.field_trial import analysis

from . import run as t


def initial(row):
    return next(
        (e for e in row["events"] if e["kind"] == "preview" and e["actor"] == "main"),
        {},
    )


def contributions(rows):
    """Only credit an actor when its successful preview is the graded file."""
    steps = []
    with t.study():
        for r in rows:
            events = r["events"]
            proposals = [e for e in events if e["kind"] == "repair-delta"]
            if not proposals:
                continue
            left, _, _, right = t.CASES[r["case"]].parts()
            final = hashlib.sha256((left + r["answer"] + right).encode()).hexdigest()
            chosen = {e["selected"] for e in events if e["kind"] == "selection"}
            authors = {
                e["actor"]
                for e in events
                if e["kind"] == "preview" and e["ok"] and e["digest"] == final
            }
            for step in proposals:
                delivered = (
                    step["outcome"] == "passed"
                    and final in chosen
                    and authors == {step["actor"]}
                    and r["public"]
                )
                steps.append(
                    {
                        "case": r["case"],
                        "model": r["model"],
                        "actor": step["actor"],
                        "method": step["action"],
                        "outcome": step["outcome"],
                        "delivered": delivered,
                        "verified": delivered and r["ok"],
                    }
                )
    return steps


def breakdown(rows):
    events = [e for r in rows for e in r["events"]]
    failed = [r for r in rows if initial(r).get("ok") is False]
    return {
        **old.summarize(rows),
        "first_preview_failed": len(failed),
        "recovered": [[r["case"], r["model"]] for r in failed if r["ok"]],
        "contributions": contributions(rows),
        "changes": dict(
            Counter(e["outcome"] for e in events if e["kind"] == "repair-delta")
        ),
        "symptoms": dict(
            Counter(e["category"] for e in events if e["kind"] == "repair-symptom")
        ),
        "local_public_pass": sum(
            e["kind"] == "repair-ablation" and e["passed"] for e in events
        ),
        "truncated_outputs": sum(r["usage"]["truncated_outputs"] for r in rows),
    }


def split(rows, cases):
    rows = [r for r in rows if r["case"] in cases]
    with t.study(), patch.object(analysis, "CASES", cases):
        contrasts = {a: analysis.compare(rows, a) for a in t.ARMS[:2]}
    by_key = {(r["case"], r["model"], r["arm"]): r for r in rows}
    pairs = []
    for case in cases:
        for model in t.base.MODELS:
            arms = {a: by_key[case, model, a] for a in t.ARMS}
            lhs, rhs = (initial(arms[a]) for a in ("previous", "recursive"))
            same = bool(lhs.get("digest")) and lhs["digest"] == rhs.get("digest")
            pairs.append(
                {
                    "case": case,
                    "model": model,
                    "same_initial": same,
                    "both_failed_same_preview": same
                    and lhs["ok"] is False
                    and rhs["ok"] is False,
                    "ok": {a: r["ok"] for a, r in arms.items()},
                }
            )
    matched = [p["ok"] for p in pairs if p["both_failed_same_preview"]]
    return {
        "arms": {a: breakdown([r for r in rows if r["arm"] == a]) for a in t.ARMS},
        "paired": contrasts,
        "pairs": pairs,
        "same_failed_start": {
            "n": len(matched),
            **{a: sum(p[a] for p in matched) for a in ("previous", "recursive")},
        },
    }


def report():
    with patch.dict(
        old.VERSIONS,
        {
            t: lambda hashes: version(
                failure_feedback_version(hashes), "../failure_feedback/trial_source"
            )
        },
    ):
        rows = old.audit(t)
    diagnostics = [
        old.read(p) for p in sorted((t.ROOT.parent / "diagnostics").glob("*.json"))
    ]
    return {
        "usage": old.summarize(rows)["usage"],
        "diagnostic_usage_excluded": {
            k: round(sum(r["usage"][k] for r in diagnostics), 8)
            for k in ("calls", "tokens", "cost", "cost_estimated", "failed_requests")
        },
        "known": split(rows, t.KNOWN),
        "fresh": split(rows, t.NEW),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
