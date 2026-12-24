"""Audit each frozen study separately. No inferred success from a protocol pause."""

import asyncio
import json
import sys
from collections import Counter
from unittest.mock import patch

from experiments.collective_runtime.audit import (
    project_delivery_version,
    project_preview_version,
)
from src.harness.project_probes import compile_project, resolve, run_panel

from . import full, run, transfer


def audit(folder):
    if folder == transfer.ROOT:
        with transfer.study():
            return _audit(folder)
    return _audit(folder)


def _audit(folder):
    read = run.run.read
    manifest = read(folder / "manifest.json")
    if folder == transfer.ROOT:
        old = project_delivery_version(run.core.source_hashes())
        with patch.object(run.core, "source_hashes", return_value=old):
            expected = transfer.manifest()
    else:
        old = project_preview_version(run.core.source_hashes())
        with patch.object(run.core, "source_hashes", return_value=old):
            expected = full.manifest() if folder == full.ROOT else run.manifest()
    if run.core.fingerprint(expected) != run.core.fingerprint(manifest):
        raise ValueError("manifest drift")
    scores = read(folder / "scores.json")
    data = []
    with patch.object(run, "ROOT", folder):
        for j, r in zip(run.jobs(), scores["rows"], strict=True):
            raw = read(run.path(*j))
            if (r["case"], r["model"], r["arm"]) != j or (
                raw["case"],
                raw["model"],
                raw["arm"],
            ) != j:
                raise ValueError("assignment drift")
            ok = (
                run.within(raw)
                and raw["status"] == "done"
                and raw["public"]
                and r["hidden"]
            )
            if (
                raw["domain"] != run.CASES[j[0]].domain
                or run.core.fingerprint(raw) != r["hash"]
                or r["within"] != run.within(raw)
                or r["ok"] != ok
            ):
                raise ValueError("receipt drift")
            data.append({**raw, **r})
    if scores["comparisons"] != {a: run.compare(data, a) for a in run.ARMS[:-1]}:
        raise ValueError("comparison drift")
    return data


def summary(data):
    result = {}
    for arm in run.ARMS:
        group = [r for r in data if r["arm"] == arm]
        events = [e for r in group for e in r["events"]]
        probes = [e for e in events if e["kind"] == "project-probe"]
        result[arm] = {
            "n": len(group),
            "ok": sum(r["ok"] for r in group),
            "public": sum(r["public"] for r in group),
            "hidden": sum(r["hidden"] for r in group),
            "rejected_by_hidden": sum(r["public"] and not r["hidden"] for r in group),
            "unfinished_valid": sum(
                r["status"] != "done" and r["hidden"] for r in group
            ),
            "over": sum(not r["within"] for r in group),
            "timeouts": sum(r["timeout"] for r in group),
            "rate_limited": sum(any(x[2] == 429 for x in r["problems"]) for r in group),
            "by_model": [
                sum(r["ok"] for r in group if r["model"] == m) for m in run.MODELS
            ],
            "by_domain": [
                sum(r["ok"] for r in group if r["domain"] == d)
                for d in ("algorithms", "project", "science")
            ],
            "cost": round(sum(r["usage"]["cost"] for r in group), 8),
            "estimated": sum(r["usage"]["cost_estimated"] for r in group),
            "tokens": sum(r["usage"]["tokens"] for r in group),
            "calls": sum(r["usage"]["calls"] for r in group),
            "delegated": sum(any(a != "main" for a in r["actors"]) for r in group),
            "previews": sum(e["kind"] == "preview" for e in events),
            "probes": len(probes),
            "witnesses": sum(e["selected"] for e in probes),
            "affected": sum(
                any(e["kind"] == "project-probe" for e in r["events"]) for r in group
            ),
            "unknown": sum(e["unknown"] for e in probes),
            "counterexamples": sum(e["failed"] > 0 for e in probes),
        }
    return result


async def replay(data):
    rows = []
    for r in data:
        c = run.CASES[r["case"]]
        p = compile_project(c.goal(), c.targets, ["public"])
        status = "not-applicable"
        if p:
            public = await run.grade(c, r["answer"])
            status = "public-failed"
            if public["ok"]:
                modules = resolve(r["answer"], p.functions)
                outcomes = (
                    await run_panel(r["answer"], p.laws, p.cases, modules, None)
                    if modules
                    else None
                )
                if not outcomes or 3 in outcomes:
                    status = "unknown"
                elif any(outcomes):
                    status = "reject"
                else:
                    status = "accept"
        rows.append({"hash": r["hash"], "status": status, "hidden": r["hidden"]})
    return rows


def review(rows):
    return dict(
        Counter(
            r["status"] + ("-correct" if r["hidden"] else "-incorrect") for r in rows
        )
    )


def read_check(folder, name, data):
    checks = run.run.read(folder / name)
    if name == "multiscale.json" and checks["source"] != run.core.fingerprint(
        project_delivery_version(run.core.source_hashes())
    ):
        raise ValueError("verifier drift")
    for r, s in zip(data, checks["rows"], strict=True):
        if (r["hash"], r["hidden"]) != (s["hash"], s["hidden"]):
            raise ValueError("replay drift")
    if review(checks["rows"]) != checks["summary"]:
        raise ValueError("replay summary drift")
    return checks["summary"]


async def main():
    for folder in (run.ROOT, full.ROOT, transfer.ROOT):
        data = audit(folder)
        print(folder.name, json.dumps(summary(data), ensure_ascii=False), flush=True)
        if folder == transfer.ROOT:
            continue
        if sys.argv[1:] == ["replay"]:
            rows = await replay(data)
            # Compare a modern replay to the frozen rows. Never label a new
            # build as the historical runtime or overwrite its receipt.
            archived = run.run.read(folder / "multiscale.json")
            if rows != archived["rows"] or review(rows) != archived["summary"]:
                raise ValueError("current replay differs from archived output")
        for name in ("replay.json", "multiscale.json"):
            print(name, read_check(folder, name, data))


if __name__ == "__main__":
    asyncio.run(main())
