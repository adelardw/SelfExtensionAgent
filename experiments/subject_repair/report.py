"""Audit the post hoc paired run, including before/after target resolution."""

import asyncio
import json
import sys
from unittest.mock import patch

from experiments.case_witness.report import summary
from experiments.collective_runtime.audit import undo
from experiments.diverse_swarm.report import audit, load, require
from src.harness.body_edit import region

from .run import ARMS, DATA, control, d, first, inputs, r, swarm_evidence


def resolution():
    out = {}
    for name, c in first.tasks.CASES.items():
        left, _, broken, right = c.parts()
        text = left + broken + right
        header = f"FILE {c.target} · lines 1–{len(text.splitlines())} of {len(text.splitlines())} (EOF)\n"
        values = []
        for fn in (control._repair_subject, swarm_evidence._repair_subject):
            with patch.object(swarm_evidence, "_repair_subject", fn):
                excerpt = swarm_evidence.focus_body(
                    header + text, c.goal(), c.target, resolve=True, compact=True
                )
            chunk = excerpt and region(c.target, excerpt)
            values.append(bool(chunk and chunk.old.rstrip() == broken.rstrip()))
        out[name] = values
    return out


def report():
    audited = audit(
        lambda h: undo(h, "continual"),
        feature="trial_subject",
        events_only={"case-witness"},
        active_arms=ARMS,
    )
    out = {"matched": resolution(), "arms": {}}
    rows = load(DATA / "scores.json")["rows"]
    for arm in ARMS:
        group = [v for v in rows if v["arm"] == arm]
        stats = audited["arms"][arm]
        runs = [load(r.repair.path_for(v["case"], v["model"], arm)) for v in group]
        body = sum(any(e["kind"] == "body-proposal" for e in x["events"]) for x in runs)
        out["arms"][arm] = {
            **summary(group),
            "body": body,
            "usage": stats["usage"],
            "over_budget": stats["over_budget"],
            "by_case": {
                k: sum(v["ok"] for v in group if v["case"][:-1] == k)
                for k in ("group", "norm")
            },
        }
    require(len(rows) == 16, "schedule")
    out["pairs"] = audited["comparisons"]["previous"]
    return out


if __name__ == "__main__":
    with inputs(), d.study():
        result = report()
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(json.dumps(result, indent=2, sort_keys=True))
