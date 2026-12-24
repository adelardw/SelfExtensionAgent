"""Integration replay of a failed draft through CodingHarness with real Lean checks."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.runtime import hitl

from ..run import PROOFS, ROOT, engine, fixtures, indent_proof, suite
from .score import read


class ProofPreview(Workspace):
    async def preview_candidate(self, name, path, source):
        assert name == "proof" and path == "proof.txt"
        return await suite.grade(self.case, source, True)

    async def snapshot_check(self, name, network=False):
        assert name == "proof" and not network
        return await suite.grade(self.case, self.path("proof.txt").read_text(), False)


class Recorded:
    def __init__(self, draft):
        self.draft = draft
        self.n = 0

    def usage(self):
        return {"calls": self.n, "tokens": 0}

    async def __call__(self, messages, schema, effort):
        assert _active.get() == "main"
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        self.n += 1
        return schema.model_validate(
            [
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": "proof.txt", "content": self.draft},
                },
                {"action": "tool", "tool": "check", "args": {"name": "proof"}},
                {"action": "finish", "summary": "Checked proof."},
            ][self.n - 1]
        )


async def run():
    report = {}
    with fixtures(), patch.object(hitl, "_work_mode", {"": "auto"}):
        for case in PROOFS:
            with TemporaryDirectory() as d:
                path = Path(d).resolve()
                goal = suite.build(path, case).goal
                first = read(ROOT / "qwen" / (case + ".selection.json"))["arms"][
                    "solo"
                ]["used"][0]
                model = Recorded(
                    indent_proof(read(ROOT / "qwen" / (first + ".json"))["source"])
                )
                config = {
                    "checks": {"proof": ["proof"]},
                    "required_checks": ["proof"],
                    "max_turns": 5,
                    "swarm_search": "adaptive",
                    "swarm_policy": "recursive",
                    "planning": "adaptive",
                    "bounded_build": True,
                    "orchestration": {
                        "enabled": True,
                        "decision": {"max_calls": 0},
                        "allocation": {
                            "enabled": True,
                            "max_model_calls": 10,
                            "integration_calls": 4,
                        },
                    },
                }
                with patch.object(ProofPreview, "case", case, create=True):
                    result = await CodingHarness(
                        path, model=model, config=config, workspace_factory=ProofPreview
                    ).run(goal)
                trace = result["swarm_search"]
                print(case, result["status"], trace, flush=True)
                assert result["status"] == "done" and result["checks_passed"] == [
                    "proof"
                ]
                assert any(e.get("strategy") == "bridge" for e in trace)
                assert any(
                    e.get("actor") == "main" and e.get("ok") is False for e in trace
                )
                report[case] = {
                    "draft": first,
                    "trace": trace,
                    "status": result["status"],
                }
    engine.freeze(ROOT / "audit" / "bridge.json", report)


if __name__ == "__main__":
    asyncio.run(run())
