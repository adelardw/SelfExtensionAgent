"""Recompute the evidence in a checkout or extracted archive with Python -S."""

import hashlib
import json
import sys
from pathlib import Path

if __package__:
    from . import audit, cascade, frontier, lazy, online_report, report, uncertainty
else:
    import audit
    import cascade
    import frontier
    import lazy
    import online_report
    import report
    import uncertainty

ROOT = Path(__file__).resolve().parents[2]


def interventions():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from experiments.contrast_admission import report as admission
    from experiments.contrast_capacity import report as capacity
    from experiments.contrast_followup import report as followup
    from experiments.contrast_fork import report as fork
    from experiments.contrast_fork import sensitivity
    from experiments.contrast_peer import report as peer
    from experiments.contrast_repair import report as repair
    from experiments.contrast_transfer import replay

    for study in (repair, peer, admission, followup, capacity, fork):
        result = study.report()
        report.require(
            result == repair.read(study.HERE / "report.json"), study.HERE.name
        )
        print(
            study.HERE.name,
            {a: s["strict"] for a, s in result["summary"]["all"].items()},
        )
        totals = result.get("physical", result)
        yield (
            totals.get("requests", totals.get("call_attempts")),
            totals["tokens"],
            totals["usd_e9"],
        )
    report.require(
        json.loads(json.dumps(replay.build()))
        == repair.read(replay.HERE / "results.json"),
        "repository replay",
    )
    print("verified archived repository folds")
    from experiments.contrast.assignments import render

    report.require(
        render() == (ROOT / "experiments/contrast/assignments.csv").read_bytes(),
        "assignment ledger",
    )
    report.require(
        fork.render(fork.rows()[1]) == (fork.HERE / "assignments.csv").read_bytes(),
        "Exercism ledger",
    )
    from experiments.contrast.availability import build
    from experiments.contrast.fork_figure import render as figure

    report.require(figure() == (report.HERE / "fork-figure.tex").read_text(), "figure")

    report.require(
        sensitivity.build() == repair.read(fork.HERE / "sensitivity.json"),
        "sensitivity",
    )
    result = build()
    report.require(
        result == repair.read(report.HERE / "availability.json"), "selection bound"
    )
    print("verified 2,040 assignment rows", result["all"])
    from experiments.contrast.queue_cost import build as backlog
    from experiments.contrast.regrade import verify as sources
    from experiments.contrast_contract.report import report as contract
    from experiments.contrast_feedback.report import report as feedback
    from experiments.contrast_line.report import report as line
    from experiments.contrast_return.report import report as recovery
    from experiments.potential_workers.controls import compute as controls

    for name, compute in (
        ("contrast/queue_cost.json", backlog),
        ("potential_workers/controls.json", controls),
        ("contrast_line/results.json", line),
        ("contrast_feedback/results.json", feedback),
        ("contrast_return/results.json", recovery),
        ("contrast_contract/results.json", contract),
        ("contrast/sources.json", sources),
    ):
        result = compute()
        report.require(result == repair.read(ROOT / "experiments" / name), name)
        print("verified", name)


def verify():
    manifest = ROOT / "SHA256SUMS-contrast"
    if manifest.exists():
        for entry in manifest.read_text().splitlines():
            digest, name = entry.split("  ", 1)
            path = (ROOT / name).resolve()
            report.require(path.is_relative_to(ROOT), "invalid path")
            report.require(
                hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
            )
    for k, prefix in [("initial", ""), ("replication", "replication/")]:
        result = report.report(bool(prefix))
        report.require(result == report.read(prefix + "report.json"), k)
        for name, value in [
            ("cascade", cascade.replay(bool(prefix))),
            ("frontier", frontier.frontier(prefix)),
            ("audit", audit.audit(prefix)),
            ("lazy", lazy.replay(prefix)),
            ("uncertainty", uncertainty.summarize(prefix, 42013 + bool(prefix))),
        ]:
            report.require(value == report.read(name + ".json")[k], name)
        print(k, result["primary_contrast"], result["primary"])
    online = online_report.verify()
    report.require(online == report.read("prospective/report.json"), "prospective")
    print("prospective", json.dumps(online["all"], sort_keys=True))
    count = tokens = usd = 0
    for root in ("", "replication", "prospective"):
        for record in (report.HERE / root / "bank").glob("*.json"):
            usage = report.read(record)["usage"]
            count += 1
            tokens += usage["tokens"]
            usd += round(usage["usd"] * 1e9)
    report.require((count, tokens, usd) == (1278, 609939, 52019735), "usage")
    for calls, usage, cost in interventions():
        count += calls
        tokens += usage
        usd += cost
    print("verified A-I", count, "attempts,", tokens, "tokens, USD", usd / 1e9)


if __name__ == "__main__":
    verify()
