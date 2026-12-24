"""Reaudit the three trials and count opportunities without pooling retests."""

import asyncio
import io
import json
from collections import Counter
from contextlib import redirect_stdout

from experiments.joint_swarm.report import require

from . import patch_probe, recheck, report, run


def diagnose(root, data):
    rows = run.v.load(root / "scores.json")["rows"]
    summary = {}
    for model, result in data.items():
        stats = summary[model] = {}
        for arm, totals in result["totals"].items():
            counts = Counter()
            formats = Counter()
            for row in rows:
                if row["arm"] != arm or row["model"] != model:
                    continue
                path = root / f"{row['case']}-{run.MODELS.index(model)}-{arm}.json"
                events = run.v.load(path)["events"]
                counts["hidden_pass_incomplete"] += row["artifact"] and not row["ok"]
                counts["tasks_with_dispatch"] += any(
                    e["kind"] == "graph-dispatch" for e in events
                )
                for e in events:
                    k = e["kind"]
                    if k == "profile-sample" and e["language"] == "py":
                        formats[e["choice"] + "/" + e["status"]] += 1
                    if k == "exchange-input":
                        counts[e["edge"]] += 1
                    if k == "graph-menu" and e["parents"]:
                        counts["menu_with_parent"] += 1
                    if k == "graph-credit":
                        counts["credited"] += 1
                        counts["positive_net"] += e["value"] > 0
                    if k == "context-assignment":
                        counts["assignments"] += 1
                        if arm == "recursive":
                            counts["after_initial_four"] += e["probability"] != 0.75
            stats[arm] = {
                "passed": totals["passed"],
                "events": counts,
                "python": formats,
            }
    return summary


async def main():
    results = {}
    for study, filename in [
        (run, "report"),
        (patch_probe, "patch_report"),
        (recheck, "recheck_report"),
    ]:
        if study is run:
            with run.study():
                data = report.report()
        else:
            buf = io.StringIO()
            with redirect_stdout(buf):
                await study.main(["report"])
            data = json.loads(buf.getvalue())
        require(
            data == run.v.load(study.ROOT.parent / (filename + ".json")),
            "reported data drift",
        )
        results[study.ROOT.name] = diagnose(study.ROOT, data)
    print(json.dumps(results, sort_keys=True, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
