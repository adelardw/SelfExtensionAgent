"""Audit the archived runs without API calls or an installed model."""

import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

from experiments.seven.paired import digest
from experiments.seven.projects import MODELS, PROJECTS, tree
from experiments.seven.transfer import CASES

ROOT = Path(__file__).parent
TRIALS = (
    "trace",
    "v2",
    "control",
    "v3",
    "final-run",
    "landed",
    "producer-run",
    "transfer-final",
)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def project(source, trial):
    # Store only a digest of the fork, never the prompts or sources.
    forks = {}
    for row in read(source):
        if "snapshot" in row:
            state = row["snapshot"]
            assert row["prefix"] == digest(state)
            enabled = state["settings"].pop("swarm_impact", None)
            assert enabled is (True if trial in TRIALS[4:] else None)
            forks[row["prefix"]] = digest(state)
            continue
        data = {
            key: row[key]
            for key in (
                "model",
                "case",
                "assignment",
                "prefix",
                "output",
                "actions",
                "stop",
                "grades",
                "accepted",
                "tokens",
                "cost",
                "calls",
                "budget",
                "interventions",
                "failed_requests",
                "edges",
            )
        }
        data["base_prefix"] = forks[row["prefix"]]
        yield data


def metric(rows):
    events = [e for row in rows for e in row.get("interventions", [])]
    return {
        "accepted": sum(r["accepted"] for r in rows),
        "hidden": sum(r["grades"] == [0, 0] for r in rows),
        "public_only": sum(r["grades"] == [0, 1] for r in rows),
        "changed": sum("edit" in r["actions"] for r in rows),
        "stops": dict(Counter(r["stop"] for r in rows)),
        "preview_effects": dict(
            Counter(e["effect"] for e in events if e["kind"] == "impact-preview")
        ),
        "visible_overruns": sum(
            e.get("visible", 0) > 0
            for e in events
            if e["kind"] in {"impact-truncation", "impact-stop"}
        ),
        "rejected": sum(e["kind"] == "impact-reject" for e in events),
        "returned_edges": sum(r["edges"] for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "cost_usd": round(sum(r["cost"] for r in rows), 9),
    }


def summarize():
    summary = {}
    for suite in ("repair", "transfer"):
        base = read(ROOT.parent / "acceptance_kernel" / (suite + ".jsonl"))
        if suite == "repair":
            original = {
                name: hashlib.sha256(tree(name)[spec[1]]).hexdigest()
                for name, spec in PROJECTS.items()
            }
            assert all(row["output"] == original[row["case"]] for row in base)
        summary["baseline-" + suite] = metric(base)
        inputs = {(x["model"], x["case"]): x["prefix"] for x in base}
        for trial in TRIALS:
            if (trial in {"control", "transfer-final"}) != (suite == "transfer"):
                continue
            rows = read(ROOT / (trial + ".jsonl"))
            cases = CASES if suite == "transfer" else PROJECTS
            assert len(rows) == 8 and {
                (r["model"], r["case"], r["assignment"]) for r in rows
            } == set(product(MODELS, cases, ("hold", "send")))
            forks = {}
            for r in rows:
                key = r["model"], r["case"]
                assert inputs[key] == r["base_prefix"]
                assert forks.setdefault(key, r["prefix"]) == r["prefix"]
                budget = r["budget"]
                assert budget["limit"] == 48000 and budget["call_limit"] == 9
                assert 0 < r["calls"] <= 9 and 0 < r["tokens"] <= 48000
                assert budget["accounted"] <= 48000 and not budget["reserved"]
                assert max(r["cost"], budget["spent_usd"]) <= 0.008
                assert r["accepted"] == (
                    r["stop"] == "complete"
                    and "check" in r["actions"]
                    and r["grades"] == [0, 0]
                    and not r["failed_requests"]
                )
                for e in r["interventions"]:
                    if e["kind"] == "impact-preview" and e.get("fixed") is not None:
                        assert e["before"] - e["after"] == e["fixed"] - e["broken"]
                        if e["effect"] == "progress":
                            assert e["fixed"] and not e["broken"]
            summary[trial] = metric(rows)
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
