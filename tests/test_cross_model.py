import asyncio
import json

import pytest
from pydantic import ValidationError

from experiments.cross_model.analysis.audit import ROOT, audit
from experiments.cross_model.portfolio import Evidence, solve
from experiments.cross_model.replication import lines
from src.coding.swarm_search import LINE_INSTRUCTION, LineDraft, collapsed_python


def test_transport():
    assert LINE_INSTRUCTION == lines.INSTRUCTION
    assert LineDraft.model_json_schema() == lines.LineDraft.model_json_schema()
    assert (
        LineDraft(lines=["def f():", "    return 3"]).content
        == "def f():\n    return 3"
    )
    for bad in ([], [" "], ["a\nb"], ["\r"], ["x\0"], ["x"] * 513, ["a" * 16001]):
        with pytest.raises(ValidationError):
            LineDraft(lines=bad)
    assert collapsed_python("def f(): if x: return 1")
    for safe in (None, "", "def f(): return 1", "def f():\n if"):
        assert not collapsed_python(safe)


def test_recovery():
    def simulate(arm, source, tests=""):
        it = iter(source)
        return solve(
            {"tests": tests},
            lambda *_: next(it),
            lambda s: (
                Evidence(True, value=int(s)) if s.isdigit() else Evidence(False, "bad")
            ),
            arm,
        )

    a = simulate("adaptive", ["1"], "check")
    assert len(a["trace"]) == 1
    a = simulate("adaptive", ["2", "1", "2"])
    assert a["selected"] == 0 and [e["reads"] for e in a["trace"]] == [0, 0, 2]
    a = simulate("adaptive", ["bad", "bad", "2"])
    assert a["vetoes"] == 1 and a["trace"][1]["negative"] and a["selected"] == 2
    assert simulate("fixed", ["1", "2", "bad"])["selected"] == 1
    assert simulate("solo", ["bad"] * 3)["selected"] is None


def test_audits():
    for path in [ROOT, ROOT / "replication"]:
        assert audit(path) == json.loads((path / "audit.json").read_text())


def test_application(tmp_path, monkeypatch):
    from test_swarm_search import Lab, Script

    from src.coding.harness import CodingHarness
    from src.coding.supervisor import _active
    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class PythonLab(Lab):
        async def preview_candidate(self, name, path, source):
            assert not self.path(path).exists()
            return {"ok": source == "def f():\n    return 3", "output": "SyntaxError"}

        async def snapshot_check(self, name, network=False):
            return {
                "ok": self.path("answer.py").read_text() == "def f():\n    return 3",
                "output": "checked",
            }

    class PythonScript(Script):
        async def __call__(self, messages, schema, effort):
            if _active.get() == "main":
                row = await super().__call__(messages, schema, effort)
                if self.n == 1:
                    row.args["path"] = "answer.py"
                return row
            assert schema is LineDraft and LINE_INSTRUCTION in messages[0]["content"]
            self.packets.append(messages)
            return schema(lines=["def f():", "    return 3"])

    model = PythonScript("def f(): if x: return 3")
    config = {
        "model": "tiny",
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "planning": "adaptive",
        "max_turns": 5,
        "bounded_build": True,
        "max_delegates": 1,
        "swarm_search": "adaptive",
        "swarm_policy": "utility",
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "local_slots": 1,
            "max_nodes": 4,
            "max_depth": 2,
            "max_branches": 1,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 5,
                "consult_after": 0,
            },
        },
    }
    engine = CodingHarness(
        tmp_path, model=model, workspace_factory=PythonLab, config=config
    )
    result = asyncio.run(engine.run("Create answer.py and check it"))
    assert len(model.packets) == 1
    assert result["checks_passed"] == ["unit"] and result["status"] == "done"
    assert any(e["kind"] == "line-recovery" for e in result["swarm_search"])
