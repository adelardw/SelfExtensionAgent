import asyncio
import sys

import pytest

from src.coding.harness import Workspace
from src.coding.progress import FailureFocus
from src.coding.tool_scope import build_window
from src.runtime import hitl


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    ws = Workspace(
        tmp_path,
        tmp_path / ".sea",
        {"unit": [sys.executable, "-I", "-c", "assert False, 'broken invariant'"]},
    )

    def call(tool, **args):
        return asyncio.run(ws.execute(tool, args))

    assert call("write", path="module.py", content="value = 1\n")["ok"]
    focus = FailureFocus(ws)
    focus.keep_check = True
    check = call("check", name="unit")
    assert not check["ok"] and "broken invariant" in check["output"]
    focus.observe(ws, "check", {"name": "unit"}, check, "11", 0)
    yield ws, focus, call
    ws._scratch.cleanup()


def mismatch(focus, ws, call):
    args = {"path": "module.py", "old": "value=1", "new": "discarded suggestion"}
    error = call("edit", **args)
    assert not error["ok"]
    focus.observe(ws, "edit", args, error, "12", 0)


def test_live_failure_recovery(workspace):
    ws, focus, call = workspace
    mismatch(focus, ws, call)
    restored = FailureFocus(ws)
    restored.keep_check = True
    packet = restored.packet(ws, 0)
    assert packet["tool"] == "check" and packet["evidence_id"] == "11"
    assert packet["blocked_edit"] == {"path": "module.py", "evidence_id": "12"}
    assert "discarded suggestion" not in restored.path.read_text()
    assert not restored.packet(ws, 1)

    def menu(available, remaining):
        state = {
            "active_failure": restored.packet(ws, 0),
            "remaining_turns": remaining,
            "failed_checks": ["unit"],
        }
        return build_window(ws, None, state, 1, available)[0]

    assert menu({"read", "edit", "check"}, 4) == {"read", "edit"}
    assert menu({"read", "edit"}, 3) == {"edit"}
    assert menu({"edit"}, 9) == {"edit"}
    assert not menu({"read"}, 9)
    restored.observe(
        ws, "read", {"path": "module.py"}, call("read", path="module.py"), "13", 0
    )
    assert menu({"read", "edit"}, 9) == {"edit"}
    assert restored.packet(ws, 0)["evidence_id"] == "11"
    mismatch(restored, ws, call)
    assert call("edit", path="module.py", old="1", new="2")["ok"]
    assert "blocked_edit" not in restored.packet(ws, 0)
    assert menu({"check", "edit", "read"}, 6) == {"check"}


def test_denial_and_original_policy_are_preserved(workspace):
    ws, focus, call = workspace
    focus.keep_check = False
    mismatch(focus, ws, call)
    assert focus.packet(ws, 0)["tool"] == "edit"
    focus.keep_check = True
    focus.observe(ws, "check", {"name": "unit"}, {"ok": False}, "14", 0)
    focus.observe(
        ws, "edit", {"path": "module.py"}, {"ok": False, "denied": True}, "15", 0
    )
    assert focus.packet(ws, 0)["evidence_id"] == "15"


def test_external_change_drops_recovery_hint(workspace):
    ws, focus, call = workspace
    mismatch(focus, ws, call)
    ws.path("module.py").write_text("value=4")
    assert "blocked_edit" not in focus.packet(ws, 0)
    assert focus.packet(ws, 0)["source_changed_since_failure"]
