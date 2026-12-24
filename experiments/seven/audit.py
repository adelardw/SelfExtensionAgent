"""Probe whether the real Swarm carries a technical observation across sessions.

No inference, project command, or real failure is needed. The injected marker
is a schema rejection, never a successful task or a promoted solution.
"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.architecture_review.audit import Planner
from src.coding.harness import CodingHarness
from src.coding.workflows import automatic_swarm
from src.harness import continual
from src.runtime import hitl


async def probe(unified=True, memory="project", profile="project"):
    rows = []

    class Trace(continual.Controller):
        def __init__(self, search):
            super().__init__(search)
            graph = search.o.harness.swarm_graph
            rows.append(
                {
                    "graph": graph.mode,
                    "persistent": self.path is not None,
                    "samples": len(self.profile.rows),
                }
            )
            if len(rows) == 1:
                self.note("py", "body", "schema")

    with (
        TemporaryDirectory() as tmp,
        patch.object(hitl, "_work_mode", {"": "auto"}),
        patch.object(continual, "Controller", Trace),
    ):
        root = Path(tmp).resolve()
        (root / "x.py").write_text("x = 0\n")
        (root / "pyproject.toml").touch()
        for sid in ("first", "second"):
            cfg = automatic_swarm(
                {
                    "model": "fixture",
                    "max_turns": 1,
                    "learn": True,
                    "swarm_continual": profile,
                    "swarm_memory": memory,
                    "swarm_unified": unified,
                    "checks": {"unit": ["@sea-python", "-m", "pytest", "-q"]},
                    "required_checks": ["unit"],
                    "orchestration": {
                        "enabled": True,
                        "allocation": {
                            "enabled": True,
                            "max_model_calls": 8,
                            "integration_calls": 4,
                        },
                    },
                }
            )
            host = CodingHarness(root, model=Planner(), config=cfg)
            await host.run("Fix x.py", session_id=sid, execution="auto")
            assert host.model.calls == 1
        assert len(rows) == 2, rows
    return {"unified": unified, "memory": memory, "profile": profile, "sessions": rows}


async def audit():
    return [
        await probe(False),
        await probe(),
        await probe(memory="session"),
        await probe(profile="session"),
    ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(audit()), indent=2))
