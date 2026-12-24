"""Replay complete two-module proposals through the current harness, with no inference."""

import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.unified_runtime.modules.evaluate import NEW, OUT, p
from src.coding.budget import budget_for
from src.coding.harness import CodingHarness


class Archived:
    def __init__(self, answer):
        self.items = iter(answer.items())

    def usage(self):
        return {"calls": 0, "tokens": 0, "cost": 0}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        item = next(self.items, None)
        if item:
            name, text = item
            return schema.model_validate(
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": name + ".py", "content": text},
                }
            )
        return schema.model_validate({"action": "finish", "summary": "Archive replay"})


async def replay(case, answer):
    cfg = p.settings(case, p.run.MODELS[0], True)
    cfg.update(max_failed_checks=1, swarm_module_drafts=False)
    cfg["orchestration"].update(max_nodes=1)
    with TemporaryDirectory() as td, p.run.run_context.request_scope("replay", "test"):
        root = Path(td).resolve()
        p.run.hitl.set_work_mode("auto")
        for name, tests in case["modules"].items():
            (root / f"test_{name}.py").write_text("\n".join(tests))

        def factory(*args):
            ws = p.Lab(*args)
            ws.case = {"modules": case["modules"]}
            return ws

        engine = CodingHarness(
            root, model=Archived(answer), config=cfg, workspace_factory=factory
        )
        r = await engine.run(case["task"], session_id="replay")
        if engine.workspace.answer() != answer:
            raise ValueError("Artifact drift")
        return {
            "passed": r["checks_passed"],
            "status": r["status"],
            "probes": [
                [e["check"], e["consistent"]]
                for e in r["swarm_search"]
                if e["kind"] == "representation-probe" and e["actor"] == "live"
            ],
        }


async def main(explicit=False):
    """Optional post-hoc diagnostic. Never use inferred input equivalence to veto a real run."""
    p.run.require_integrity()
    rows = []
    for row in p.run.load(OUT / "report.json"):
        key, m, enabled = row["job"]
        case = {**p.TASKS, **NEW}[key]
        raw = p.run.load(OUT / f"{key}-{m}-{int(enabled)}.json")
        if p.run.fingerprint(raw) != row["hash"]:
            raise ValueError("Trial drift")
        if not row["done"]:
            continue
        if explicit:
            params = re.findall(
                r"\b\w+\((\w+)\) for a one-pass iterable\b", case["task"]
            )
            if len(params) == 1:
                case = dict(case, task=case["task"] + f" {params[0]} is a one-pass iterable.")
        result = await replay(case, raw["answer"])
        rows.append(dict(result, job=row["job"], hidden=row["hidden"]))
    print(json.dumps(rows, indent=2))
    report = Path(__file__).with_name("explicit.json" if explicit else "report.json")
    if report.exists():
        if p.run.load(report) != rows:
            raise ValueError("Replay drift")
    else:
        p.run.save(report, rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--explicit", action="store_true")
    asyncio.run(main(parser.parse_args().explicit))
