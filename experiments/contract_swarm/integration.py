"""Replay the first failed drafts through the application with real isolated graders."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.recursive_swarm.audit.bridge import ProofPreview, Recorded
from src.coding.harness import CodingHarness
from src.coding.swarm_evidence import indent_proof
from src.runtime import hitl

from .projects import PROOFS, fixtures, suite
from .run import ROOT, engine, read


async def run():
    report = {}
    for case in PROOFS:
        with (
            fixtures(case),
            patch.object(hitl, "_work_mode", {"": "auto"}),
            TemporaryDirectory() as d,
        ):
            folder = Path(d).resolve()
            goal = suite.build(folder, case).goal
            first = read(ROOT / "qwen" / (case + ".selection.json"))["arms"]["solo"][
                "used"
            ][0]
            model = Recorded(
                indent_proof(read(ROOT / "qwen" / (first + ".json"))["source"])
            )
            cfg = {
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
                    folder, model=model, config=cfg, workspace_factory=ProofPreview
                ).run(goal)
            trace = result["swarm_search"]
            print(
                case,
                result["status"],
                [(e["kind"], e.get("actor")) for e in trace],
                flush=True,
            )
            assert result["checks_passed"] == ["proof"] and result["status"] == "done"
            report[case] = {"first": first, "trace": trace, "status": result["status"]}
    engine.freeze(ROOT / "integration.json", report)


if __name__ == "__main__":
    asyncio.run(run())
