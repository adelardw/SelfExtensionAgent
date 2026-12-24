import asyncio
import json

import pytest
from test_swarm_search import CodingHarness, Script, Workspace

from src.coding.workflows import automatic_swarm
from src.harness.compact_edit import Changes
from src.harness.module_edit import Module, python_text, reports, target
from src.runtime import hitl


def test_single_observed_target():
    assert target("In pkg/a.py add division. Only edit pkg/a.py.") == "pkg/a.py"
    for task in (
        "Explain pkg/a.py",
        "Fix a.py and b.py",
        "Fix tests/a.py",
        "Fix conftest.py",
        "Fix foo_test.py",
    ):
        assert target(task) is None
    assert not Module.observed("a.py", "FILE a.py · lines 1–1 of 2\nx = 1")
    assert not Module.observed("a.py", "FILE a.py · lines 1–2 of 2 (EOF)\nx = 1")
    assert not Module.observed("a.py", "FILE b.py · lines 1–1 of 1 (EOF)\nx = 1")
    original = Module.observed(
        "a.py", "FILE a.py · lines 1–1 of 1 (EOF)\ndef f(): return 0"
    )
    for proposal in (
        "x = 1",
        "def f():",
        "def f(): return 0",
        "plain prose\n```py\ndef f(): return 2\n```",
    ):
        with pytest.raises(ValueError):
            original.replacement(python_text(proposal))
    assert original.replacement(python_text("```python\ndef f(): return 2\n```"))[
        "new"
    ].endswith("2")


def test_consumes_only_current_reports():
    report = {
        "id": "worker",
        "summary": "trace",
        "evidence_present": True,
        "status": "done",
    }
    context = {
        "subtasks": {
            "items": [
                report,
                dict(report, evidence_present=False),
                dict(report, status="running"),
                dict(report, stale_parent_files=["file"]),
            ]
        }
    }
    assert reports(context) == [{"id": "worker", "summary": "trace"}]


def test_preview_rejection_reaches_next_proposal(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "util.py"
    path.write_text("x = 0\n")
    calls = []

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            assert path.read_text() == "x = 0\n"
            calls.append("preview")
            return {
                "ok": source == "x = 2\n",
                "output": "expected two",
                "exit_code": int(source != "x = 2\n"),
            }

        async def snapshot_check(self, name, network=False):
            calls.append("test")
            ok = path.read_text() == "x = 2\n"
            return {"ok": ok, "output": "expected two", "exit_code": int(not ok)}

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            if schema is Changes:
                packet = json.loads(messages[-1]["content"])
                if "preview" in calls:
                    assert "+x = 1" in packet["untrusted_feedback"]["rejected_diff"]
                return Changes(
                    edits=[
                        {
                            "start": 1,
                            "end": 1,
                            "lines": ["x = 2" if "preview" in calls else "x = 1"],
                        }
                    ]
                )
            if not calls or calls[-1] != "test":
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "unit"}}
                )
            return schema.model_validate({"action": "finish", "summary": "Done"})

    cfg = automatic_swarm(
        {
            "backend": "openrouter",
            "action_protocol": "tools",
            "planning": "adaptive",
            "model": "fixture",
            "required_checks": ["unit"],
            "checks": {"unit": ["unit"]},
            "max_turns": 8,
            "learn": False,
            "orchestration": {
                "enabled": True,
                "max_nodes": 1,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 9,
                    "integration_calls": 4,
                },
            },
        }
    )
    host = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    result = asyncio.run(host.run("In util.py change x to two. Verify with unit."))
    assert calls == ["test", "preview", "preview", "test"]
    assert result["status"] == "done" and result["checks_passed"] == ["unit"]
