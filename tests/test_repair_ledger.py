"""Revisions, loss of coverage, and recombination through the real loop."""

import asyncio
import json
from itertools import product

import pytest

from src.harness.repair_ledger import Ledger, compose, sample
from src.harness.swarm_evidence import focus_body
from src.runtime import hitl


def suite_log(*failed, total=3):
    return {
        "ok": not failed,
        "output": "".join(
            f"FAILED tests/test_unit.py::{name} - details\n" for name in failed
        )
        + (f"{len(failed)} failed, " if failed else "")
        + f"{total - len(failed)} passed in 0.02s",
    }


def test_agreement_and_privacy():
    ledger = Ledger()
    ledger.observe("first", "unit", suite_log("secret1", "secret2"))
    ledger.observe("second", "unit", suite_log("secret1", "secret3"))
    assert ledger.summary("second") == [{"fixed": 1, "new_failures": 1, "remaining": 2}]
    assert list(ledger.peers("first", "unit")) == ["second"]
    assert not list(ledger.peers("first", "different"))
    ledger.observe("third", "unit", suite_log("secret1", total=2))
    assert not ledger.summary("first") and not list(ledger.peers("first", "unit"))
    assert not Ledger().rows
    assert not sample("2 passed in 0.01s\n3 passed in 0.1s", passed=True)
    assert not sample("2 passed, 1 skipped in 0.1s", passed=True)
    assert not sample("2 passed in 0.1s", passed=False)
    assert not sample("1 failed in 0.1s", passed=False)
    assert (
        sample("==== 2 passed, 3 deselected in 0.1s ====", passed=True).deselected == 3
    )


def test_all_nonoverlapping_masks():
    def code(mask):
        return "\n".join(f"    x{i} = {int(bit)}" for i, bit in enumerate(mask))

    masks = list(product((0, 1), repeat=4))
    original = code(masks[0])
    for a, b in product(masks[1:], repeat=2):
        got = compose(original, code(a), code(b))
        if any(x and y for x, y in zip(a, b, strict=True)):
            assert got is None
        else:
            assert got == code([x or y for x, y in zip(a, b, strict=True)])
    assert compose(original, "    return 2", code(masks[1])) is None
    assert compose(original, "    return (", code(masks[1])) is None


def test_specific_target_not_two_instructions():
    text = "FILE f.py (EOF)\ndef scale(x):\n    return x\n\ndef transform(x):\n    return scale(x)-1"
    goal = "Fix f.py. transform mishandles boundary cases at zero scale."
    assert focus_body(text, goal, "f.py") is None
    assert "def transform" in focus_body(text, goal, "f.py", resolve=True)
    for goal in (
        "Fix transform and scale in f.py",
        "Fix transform, scale in f.py",
        "Fix scale and transform in f.py",
    ):
        assert not focus_body(text, goal, "f.py", resolve=True)
    assert not focus_body(
        text.replace("return scale(x)", "return x"),
        "Fix f.py. transform depends on scale",
        "f.py",
        resolve=True,
    )
    assert not focus_body(
        text + "\ndef transform(x):\n    return scale(x)",
        "Fix f.py. transform depends on scale",
        "f.py",
        resolve=True,
    )


@pytest.mark.parametrize("scenario", ["join", "off", "shrunk", "live", "mismatch"])
def test_checked_loop(tmp_path, monkeypatch, scenario):
    from test_swarm_search import CodingHarness, Script, Workspace

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "calc.py"
    body = "    a = x - 1\n    b = y - 2\n    return a, b"
    path.write_text("def adjust(x, y):\n" + body + "\n")
    left = body.replace("x -", "x +")
    right = body.replace("y -", "y +")
    both = left.replace("y -", "y +")

    def check(code):
        return suite_log(
            *(
                name
                for term, name in (("x -", "first"), ("y -", "second"))
                if term in code
            )
        )

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            assert body in path.read_text()
            if scenario == "shrunk":
                return suite_log(total=1)
            if scenario == "mismatch":
                return suite_log(total=4)
            return check(source)

        async def snapshot_check(self, name, network=False):
            if self.changed and scenario == "live":
                return suite_log(total=1)
            return check(path.read_text())

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            if "content" in schema.model_fields:
                self.packets.append(json.loads(messages[-1]["content"]))
                if scenario in ("join", "off"):
                    return schema(content=left if self.n == 1 else right)
                return schema(content=both)
            return schema.model_validate({"action": "finish", "summary": "ok"})

    cfg = {
        "model": "tiny",
        "backend": "openrouter",
        "action_protocol": "tools",
        "reproduce_first": True,
        "repair_body": True,
        "adaptive_tools": True,
        "checks": {"public": ["public"]},
        "required_checks": ["public"],
        "planning": "adaptive",
        "max_turns": 6,
        "swarm_policy": "recursive",
        "swarm_recovery": True,
        "swarm_search": "adaptive",
        "swarm_repair_ledger": scenario != "off",
        "max_delegates": 1,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_nodes": 5,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 5,
            },
        },
    }
    model = Model()
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        engine.run("Fix calc.py in function adjust. Check public then finish.")
    )
    events = result["swarm_search"]
    assert (result["status"] == "done") == (scenario == "join"), [
        (e["kind"], e.get("actor")) for e in events
    ]
    if scenario == "join":
        assert both in path.read_text()
        assert any(
            e["kind"] == "repair-composition" and e["passed"] and e["peer"] == "main"
            for e in events
        )
        assert any("withheld" in w for w in result["warnings"])
        assert any(
            "check_changes" in str(packet.get("possible_issues", {}))
            for packet in model.packets[1:]
        )
    elif scenario == "off":
        assert body in path.read_text()
        assert not any(e["kind"] == "repair-composition" for e in events)
    else:
        assert any(e["kind"] == "repair-incomparable" for e in events)
        if scenario != "live":
            assert body in path.read_text()


def test_skip_not_valid_success_oracle():
    from src.harness.repair_ledger import changed_coverage

    baseline = sample(suite_log("first")["output"], passed=False)
    assert changed_coverage(
        {"ok": True, "output": "2 passed, 1 skipped in 0.21s"}, baseline
    )
    assert changed_coverage({"ok": True, "output": "1 xfailed in 0.21s"}, baseline)
    assert not changed_coverage({"ok": True, "output": "lean ok"}, baseline)
    assert not changed_coverage(suite_log(), baseline)
    assert changed_coverage(
        {"ok": True, "output": "3 passed, 1 deselected in 0.21s"}, baseline
    )
