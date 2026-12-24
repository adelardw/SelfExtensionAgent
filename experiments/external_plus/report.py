"""Reconcile immutable experiments without inference or execution of saved answers."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import (
    external_body_version,
    external_first_version,
    external_paging_version,
    joint_delivery_version,
)
from experiments.field_trial import analysis, repair
from experiments.independent_references.report import _audit

from . import body, confirm, formats, paging, releases, scope
from . import run as pilot
from .run import MODELS, run

VERSIONS = {
    pilot: joint_delivery_version,
    confirm: external_first_version,
    formats: external_paging_version,
    releases: external_first_version,
    paging: external_paging_version,
    body: external_body_version,
    scope: external_body_version,
}
core = run.core
read = run.run.read


def audit(series):
    hashes = VERSIONS[series](core.source_hashes())
    with series.study(), patch.object(core, "source_hashes", return_value=hashes):
        expected = series.manifest()
        if series in (pilot, confirm, formats):
            rows = _audit(series.ROOT, expected)
            if series is formats:
                for r in rows:
                    base = formats.draft(r["case"], r["model"])
                    combined = {
                        **r,
                        "actors": base["actors"] + r["actors"],
                        "seconds": base["seconds"] + r["seconds"],
                        "usage": dict(r["usage"]),
                    }
                    for key in ("tokens", "cost", "calls", "failed_requests"):
                        combined["usage"][key] += base["usage"][key]
                    if not run.within(combined):
                        raise ValueError("combined replay over budget")
            return rows
        folder = series.ROOT
        if core.fingerprint(read(folder / "manifest.json")) != core.fingerprint(
            expected
        ):
            raise ValueError(f"{folder.name} manifest drift")
        scores = read(folder / "scores.json")
        jobs = [j for i in range(len(series.CASES)) for j in series.jobs(i)]
        rows = []
        for job, mark in zip(jobs, scores["rows"], strict=True):
            raw = read(repair.path_for(*job))
            within = analysis.within(raw)
            for record in (raw, mark):
                if (record["case"], record["model"], record["arm"]) != job:
                    raise ValueError("assignment drift")
            expected_mark = {
                "case": job[0],
                "model": job[1],
                "arm": job[2],
                "artifact": mark["artifact"],
                "ok": mark["artifact"]
                and within
                and raw["public"]
                and raw["status"] == "done",
                "hash": core.fingerprint(raw),
                "public": raw["public"],
                "domain": series.CASES[job[0]].domain,
                "stop": raw["stop"],
                "tokens": raw["usage"]["tokens"],
                "cost": raw["usage"]["cost"],
                "workers": len(set(raw["actors"]) - {"main"}),
                "over_budget": not within,
            }
            if (
                raw["usage"]["model"] != job[1]
                or raw["domain"] != mark["domain"]
                or mark != expected_mark
            ):
                raise ValueError("release receipt drift")
            rows.append({**raw, **mark, "within": within, "hidden": mark["artifact"]})
        if scores["paired"] != {a: analysis.compare(rows, a) for a in series.ARMS[:2]}:
            raise ValueError("release comparison drift")
        return rows


def summarize(rows):
    events = [e for r in rows for e in r["events"]]
    alerts = [
        r
        for r in rows
        if any(e["kind"] == "refute-observe" and e["failed"] > 0 for e in r["events"])
    ]
    return {
        "alerts": len(alerts),
        "alerts_on_correct": sum(r["hidden"] for r in alerts),
        "n": len(rows),
        "passed": sum(r["ok"] for r in rows),
        "public": sum(r["public"] for r in rows),
        "public_false_positive": sum(r["public"] and not r["hidden"] for r in rows),
        "over_budget": sum(not r["within"] for r in rows),
        "passed_by_model": {
            m: sum(r["ok"] for r in rows if r["model"] == m) for m in MODELS
        },
        "passed_by_domain": {
            d: sum(r["ok"] for r in rows if r["domain"] == d)
            for d in sorted({r["domain"] for r in rows})
        },
        "usage": {
            k: round(sum(r["usage"][k] for r in rows), 8)
            for k in ("calls", "tokens", "cost", "cost_estimated", "failed_requests")
        },
        "http429_runs": sum(
            any(problem[-1] == 429 for problem in r["problems"]) for r in rows
        ),
        "with_helpers": sum(bool(set(r["actors"]) - {"main"}) for r in rows),
        "events": dict(Counter(e["kind"] for e in events)),
        "usable_panels": sum(
            e["kind"] == "refute-panel" and e["count"] > 0 for e in events
        ),
        "stop": dict(Counter(r.get("stop", r["status"]) for r in rows)),
    }


def report():
    if pilot.CASES.keys() & confirm.CASES.keys():
        raise ValueError("overlapping splits")
    result = {}
    all_rows = []
    check = read(Path(__file__).with_name("recheck.json"))
    if check["script_hash"] != core.fingerprint(
        Path(__file__).with_name("recheck.py").read_text()
    ) or set(check["inputs"]) != set(pilot.CASES) | set(confirm.CASES):
        raise ValueError("independent grader drift")
    for series in VERSIONS:
        rows = audit(series)
        all_rows.extend(rows)
        if series in (pilot, confirm, formats):
            for row, mark in zip(rows, check["results"][series.ROOT.name], strict=True):
                if mark["hash"] != row["hash"] or mark["matches"] != (
                    mark["hidden"] == row["hidden"]
                ):
                    raise ValueError("separate grade drift")
        scores = read(series.ROOT / "scores.json")
        result[series.ROOT.name] = {
            "scores_fingerprint": core.fingerprint(scores),
            "manifest_fingerprint": core.fingerprint(
                read(series.ROOT / "manifest.json")
            ),
            "arms": {
                a: summarize([r for r in rows if r["arm"] == a]) for a in series.ARMS
            },
            "contrasts": scores.get("comparisons", scores.get("paired")),
        }
    # Replays supply only their extra calls. Never pool their success rates.
    overall = summarize(all_rows)
    result["accounting"] = {
        k: overall[k] for k in ("n", "usage", "http429_runs", "over_budget")
    }
    result["recheck"] = {
        "inputs_across_tasks": sum(check["inputs"].values()),
        "fingerprint": core.fingerprint(check),
        "agreement": {
            name: sum(v["matches"] for v in rows)
            for name, rows in check["results"].items()
        },
    }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
