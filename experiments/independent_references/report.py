"""Audit the sealed cloud study and replay prior answers without showing test labels."""

import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime.audit import reference_delivery_version, version
from experiments.project_information import report
from src.harness.project_probes import compile_project
from src.harness.references import compare, observe

from .run import ROOT, manifest, run, study


def delivery_sources():
    return reference_delivery_version(run.core.source_hashes())


def initial_sources():
    return version(delivery_sources(), "../independent_references/first")


def audit():
    with (
        study(),
        patch.object(run.core, "source_hashes", return_value=initial_sources()),
    ):
        return _audit(ROOT, manifest())


def audit_transfer():
    from . import transfer as paired

    with (
        paired.study(),
        patch.object(run.core, "source_hashes", return_value=delivery_sources()),
    ):
        return _audit(paired.ROOT, paired.manifest())


def _audit(folder, expected_manifest):
    read = run.run.read
    if run.core.fingerprint(read(folder / "manifest.json")) != run.core.fingerprint(
        expected_manifest
    ):
        raise ValueError("manifest drift")
    scores = read(folder / "scores.json")
    data = []
    for job, mark in zip(run.jobs(), scores["rows"], strict=True):
        raw = read(run.path(*job))
        for row in (raw, mark):
            if (row["case"], row["model"], row["arm"]) != job:
                raise ValueError("assignment drift")
        expected = (
            run.within(raw)
            and raw["status"] == "done"
            and raw["public"]
            and mark["hidden"]
        )
        if (
            raw["domain"] != run.CASES[job[0]].domain
            or run.core.fingerprint(raw) != mark["hash"]
            or run.within(raw) != mark["within"]
            or mark["ok"] != expected
        ):
            raise ValueError("receipt drift")
        data.append({**raw, **mark})
    if scores["comparisons"] != {a: run.compare(data, a) for a in run.ARMS[:-1]}:
        raise ValueError("comparison drift")
    return data


def describe(rows):
    results = {a: v for a, v in report.summary(rows).items() if v["n"]}
    for arm, summary in results.items():
        group = [r for r in rows if r["arm"] == arm]
        events = [
            e for r in group for e in r["events"] if e["kind"].startswith("reference-")
        ]
        checkpoints = [e for e in events if e["kind"] == "reference-check"]
        summary["reference_events"] = dict(Counter(e["kind"] for e in events))
        summary["max_precision"] = max((e["precision"] for e in checkpoints), default=0)
        summary["witnesses_by_check"] = {
            k: sum(e[k] for e in checkpoints)
            for k in ("shared", "failed", "unknown", "skipped", "escalated")
        }
        summary["by_task"] = {
            name: sum(r["ok"] for r in group if r["case"] == name)
            for name in sorted({r["case"] for r in group})
        }
        summary["exposed_runs"] = sum(
            any(e["kind"] == "reference-check" for e in r["events"]) for r in group
        )
        summary["live_runs"] = sum(
            any(
                e["kind"] == "reference-check" and e["actor"] == "live"
                for e in r["events"]
            )
            for r in group
        )
        summary["problem_types"] = dict(
            Counter(str(p[1]) for r in group for p in r["problems"])
        )
    return results


async def replay():
    items = []
    from .run import CASES

    for row in audit():
        task = CASES[row["case"]]
        project = compile_project(task.goal(), task.targets, ["public"])
        refs = project.references if project else None
        if not (refs and refs.panel and row["public"]):
            continue
        requests = [(n, c.args) for c in refs.panel for n in c.names]
        observed = await observe(row["answer"], requests, None)
        bad, shared, unknown = (
            compare(refs.panel, observed) if observed else ([], 0, len(requests))
        )
        items.append(
            {
                "case": row["case"],
                "hash": row["hash"],
                "failed": len(bad),
                "shared": shared,
                "unknown": unknown,
                "hidden": row["hidden"],
            }
        )
    return {"source": run.core.fingerprint(run.core.source_hashes()), "rows": items}


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        result = asyncio.run(replay())
        archive = run.run.read(ROOT / "joint_replay.json")
        if (
            archive["source"] != run.core.fingerprint(delivery_sources())
            or archive["rows"] != result["rows"]
        ):
            raise ValueError("current replay differs from archived probes")
        print(
            Counter(
                (r["case"], r["hidden"], bool(r["failed"]), bool(r["unknown"]))
                for r in result["rows"]
            )
        )
    elif sys.argv[1:] == ["transfer"]:
        print(json.dumps(describe(audit_transfer()), indent=2))
    else:
        print(json.dumps(describe(audit()), indent=2))
