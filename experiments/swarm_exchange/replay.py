"""Offline scheduling sensitivity. Frozen outputs cannot respond to a changed prompt."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.runtime import hitl

from .run import ARMS, MODELS, ROOT, manifest, run, settings, source, study

OUT = Path(__file__).with_name("replay.json")


def proposals(name, model):
    # No public flags, grades, or other model's answers are sent to the controller.
    return [
        json.loads(
            (source.ROOT / f"{name}-{MODELS.index(model)}-{arm}.json").read_bytes()
        )["answer"]
        for arm in ("previous", "recursive")
    ]


class Tape:
    """One deterministic owner, two archived alternatives per file in fixed order."""

    def __init__(self, cfg, start, alternatives):
        self.config = cfg
        self.start = iter(start.items())
        self.alternatives = alternatives
        self.calls = self.units = 0
        self.positions = Counter()
        self.checked = False
        self.edges = Counter()
        self.cost = self.reserved = 0.0

    def usage(self):
        return {"calls": self.calls, "tokens": self.units, "cost": 0.0}

    async def __call__(self, messages, schema, effort):
        if _active.get() == "main":
            pair = next(self.start, None)
            if pair:
                path, code = pair
                output = {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": path, "content": code},
                }
            elif not self.checked:
                self.checked = True
                output = {"action": "tool", "tool": "check", "args": {"name": "public"}}
            else:
                output = {"action": "finish", "summary": "Fixed replay ended."}
        else:
            packet = json.loads(messages[-1]["content"])
            path = packet["target"]
            for edge in ("peer_evidence", "parent_evidence"):
                if edge in packet.get("possible_issues", {}):
                    self.edges[edge] += 1
            index = self.positions[path]
            self.positions[path] += 1
            code = self.alternatives[index % 2][path]
            if "lines" in schema.model_fields:
                output = {"lines": code.splitlines()}
            elif "choice" in schema.model_fields:
                output = {"choice": 0, "counterexample": ""}
            else:
                output = {"content": code}
        # A proxy for scheduling only. No tokenizer, provider or monetary charge.
        size = len(json.dumps([messages, output], ensure_ascii=False).encode())
        units = (size + 2) // 3
        with budget_for(self).reserve(units) as admission:
            admission.sent = True
            self.calls += 1
            self.units += units
            await asyncio.sleep(0)
            return schema.model_validate(output)


async def attempt(name, model, arm, order):
    case = source.CASES[name]
    cfg = settings(arm, model)
    choices = proposals(name, model)
    if order:
        choices.reverse()
    draft = source.draft(name)
    tape = Tape(cfg, {path: draft[path] for path in case.targets}, choices)
    with (
        TemporaryDirectory() as directory,
        patch.object(hitl, "_work_mode", {"": "auto"}),
    ):
        root = Path(directory).resolve()
        (root / "public.py").write_text(case.public)

        def lab(*args):
            ws = source.pilot.full.Lab(*args)
            ws.case = case
            return ws

        agent = CodingHarness(
            root,
            model=tape,
            config=cfg,
            workspace_factory=lab,
            system_prompt=run.PROMPT,
        )
        start = monotonic()
        result = await agent.run(case.goal(), reasoning="auto", session_id="replay")
        elapsed = monotonic() - start
        files = agent.workspace.answer()
        events = result.get("swarm_search", [])
        budget = agent.token_budget.packet()
        groups = [e for e in events if e["kind"] == "recursive-group"]
        full = await run.grade(case, files, True)
        within = tape.calls <= 12 and budget["accounted"] <= 64000 and elapsed <= 320
        return {
            "case": name,
            "order": order,
            "model": model,
            "arm": arm,
            "inputs": run.core.fingerprint([source.draft(name), choices]),
            "final": run.core.fingerprint(files),
            "state": result["completion"]["state"],
            "public": "public" in result["checks_passed"],
            "full": full["ok"],
            "ok": result["status"] == "done"
            and full["ok"]
            and "public" in result["checks_passed"]
            and within,
            "within": within,
            "calls": tape.calls,
            "workers": budget["auxiliary_calls"],
            "pair": any(len(e["roles"]) >= 2 for e in groups),
            "nested": any(e["level"] > 1 for e in groups),
            "edges": dict(tape.edges),
            "timeout": full.get("timed_out", False),
            "actions": [
                e["selected"] for e in events if e["kind"] == "recovery-choice"
            ],
            "unavailable": sum(e["kind"] == "unavailable" for e in events),
        }


def summarize(rows):
    by_key = {(r["case"], r["model"], r["order"], r["arm"]): r for r in rows}
    keys = [(k, m, i) for k in source.CASES for m in MODELS for i in range(2)]
    if len(rows) != len(by_key) or set(by_key) != {(*k, a) for k in keys for a in ARMS}:
        raise ValueError("unbalanced assignment")
    for k in keys:
        if len({by_key[*k, a]["inputs"] for a in ARMS}) != 1:
            raise ValueError("unmatched proposals")
    out = {}
    for arm in ARMS:
        group = [by_key[*k, arm] for k in keys]
        out[arm] = {
            f: sum(r[f] for r in group)
            for f in (
                "ok",
                "public",
                "full",
                "calls",
                "workers",
                "within",
                "pair",
                "nested",
                "timeout",
                "unavailable",
            )
        }
        for edge in ("peer_evidence", "parent_evidence"):
            out[arm][edge] = sum(edge in r["edges"] for r in group)
    diffs = {}
    for a, b in [
        ("both", "legacy"),
        ("isolated", "legacy"),
        ("horizontal", "isolated"),
        ("vertical", "isolated"),
        ("both", "horizontal"),
        ("both", "vertical"),
    ]:
        differences = [
            int(by_key[*k, a]["ok"]) - int(by_key[*k, b]["ok"]) for k in keys
        ]
        diffs[a + "-" + b] = {
            "wins": differences.count(1),
            "losses": differences.count(-1),
            "ties": differences.count(0),
        }
    return {"arms": out, "paired": diffs}


async def main():
    with study():
        run.core.freeze(ROOT / "manifest.json", manifest())
        rows = []
        for k, m, a in run.jobs():
            for i in range(2):
                row = await attempt(k, m, a, i)
                rows.append(row)
                print(len(rows), k, a, row["state"], row["edges"], flush=True)
        result = {"rows": rows, **summarize(rows)}
        print(result["arms"])
        run.core.freeze(OUT, result)


if __name__ == "__main__":
    asyncio.run(main())
