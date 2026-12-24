"""One real consultation and module repair, with a deterministic offline model."""

import asyncio
import json

import pytest

from experiments.seven.projects import settings
from src.coding.budget import budget_for
from src.coding.harness import CodingHarness, Workspace
from src.coding.orchestration import Orchestrator
from src.coding.supervisor import _active
from src.harness.compact_edit import Changes
from src.runtime import hitl


@pytest.mark.parametrize("arm", ["solo", "masked", "visible"])
def test_advisory_report_bypasses_exchange_counter(tmp_path, monkeypatch, arm):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "util.py"
    path.write_text("x = 0\n")
    calls = []
    delivered = []
    marker = "Observed zero in util.py"
    original = Orchestrator.subtask_ledger

    def ledger(self, parent="main"):
        packet = original(self, parent)
        if arm == "masked":
            for item in packet["items"]:
                item["summary"] = "?" * len(item["summary"])
        return packet

    monkeypatch.setattr(Orchestrator, "subtask_ledger", ledger)

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            return {"ok": source == "x = 2\n", "output": "preview", "exit_code": 0}

        async def snapshot_check(self, name, network=False):
            calls.append("check")
            ok = path.read_text() == "x = 2\n"
            return {"ok": ok, "output": "expected two", "exit_code": int(not ok)}

    class Model:
        def usage(self):
            return {"tokens": 0, "calls": len(calls) - calls.count("check")}

        async def __call__(self, messages, schema, effort):
            with budget_for(self).reserve(100) as reservation:
                reservation.sent = True
            if _active.get() != "main":
                if "read" not in calls:
                    calls.append("read")
                    return schema.model_validate(
                        {"action": "tool", "tool": "read", "args": {"path": "util.py"}}
                    )
                calls.append("report")
                return schema.model_validate({"action": "finish", "summary": marker})
            if schema is Changes:
                calls.append("proposal")
                packet = json.loads(messages[-1]["content"])
                delivered.extend(packet["untrusted_reports"])
                assert (marker in json.dumps(messages)) == (arm == "visible")
                return Changes(edits=[{"start": 1, "end": 1, "lines": ["x = 2"]}])
            calls.append("main")
            if calls.count("check") < 2:
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "unit"}}
                )
            return schema.model_validate({"action": "finish", "summary": "Done"})

    cfg = settings("fixture", "D")
    cfg.update(checks={"unit": ["unit"]}, required_checks=["unit"], worker_turns=2)
    cfg["orchestration"]["allocation"].update(
        consult_after=int(arm != "solo"), require_paired=False
    )
    host = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    result = asyncio.run(host.run("In util.py change x to two. Verify with unit."))
    expected = {"visible": [marker], "masked": ["?" * len(marker)], "solo": []}
    assert [r["summary"] for r in delivered] == expected[arm], calls
    assert result["status"] == "done"
    assert result["token_budget"]["auxiliary_calls"] == (0 if arm == "solo" else 2)
    assert result["swarm_runtime"]["returned_edges"] == 0
