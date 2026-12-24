import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.coding.control import SessionControl
from src.coding.harness import Workspace
from src.harness.impact import (
    BodyEdit,
    Impact,
    assertions,
    delta,
    parse_trace,
    propose_body,
    rank,
    replay,
)
from src.harness.module_edit import Module
from src.harness.repair_ledger import Sample, measurement
from src.runtime import hitl

SOURCE = """def up(x):
    "Preserve this contract."
    return x - 1

def down(x):
    return x + 1

def unused(x):
    return x
"""
MODULE = Module("unit.py", SOURCE)
CHECK = ["@sea-python", "-m", "pytest", "-q", "--tb=short"]
NAMES = ["test_unit.py::test_up", "test_unit.py::test_down", "test_unit.py::test_zero"]
ROWS = [[NAMES[0], False, [3]], [NAMES[1], False, [6]], [NAMES[2], True, [9]]]


def report(fail, diagnostic="E   assert -1 == 1"):
    lines = [diagnostic, *("FAILED " + NAMES[i] + " - error" for i in fail)]
    summary = []
    if fail:
        summary.append(f"{len(fail)} failed")
    if len(fail) < 3:
        summary.append(f"{3 - len(fail)} passed")
    lines.append(", ".join(summary) + " in <duration>")
    return {"ok": not fail, "exit_code": int(bool(fail)), "output": "\n".join(lines)}


def state():
    orig = report([0, 1])
    return parse_trace(
        {**orig, "output": orig["output"] + "\nSEA_LINES " + json.dumps(ROWS)},
        measurement(orig),
        SOURCE,
    )


def test_equivalence():
    def panel(n, total):
        cases = {str(i): not n & (1 << i) for i in range(4)}
        value = measurement({"ok": not n, "case_outcomes": cases})
        return Sample(total, value.failed, 0, value.cases)

    got = []
    for comparable in (False, True):
        for a in range(16):
            for b in range(16):
                effect = delta(panel(a, 4), panel(b, 4 if comparable else 5))
                assert (effect == "progress") == (comparable and a != b and a | b == a)
                got.append("Effect." + effect)
    if shutil.which("lean"):
        proof = (
            Path(__file__).resolve().parents[1]
            / "experiments/repair_impact/Impact.lean"
        )
        assert (
            subprocess.check_output(
                ["lean", "--run", str(proof)], text=True
            ).splitlines()
            == got
        )


def test_progress_composes_only_disjoint_changes():
    trace = state()
    assert [s.name for s in trace.sites] == ["up", "down"]
    first = trace.choose()
    trial = trace.patch(MODULE, first, "y = x + 1\nreturn y")
    assert '"Preserve this contract."' in trial["new"]
    assert trace.observe(first, report([1]), confirmed=True) == "progress"
    second = trace.choose()
    with pytest.raises(ValueError):
        trace.patch(MODULE, first, "return 0")
    combined = trace.patch(MODULE, second, "return x - 1")
    assert "return y" in combined["new"] and "return x - 1" in combined["new"]
    assert combined["old"] == SOURCE == MODULE.old
    assert trace.observe(second, report([])) == "progress"
    assert set(trace.kept) == {first}


@pytest.mark.parametrize(
    "value,effect",
    [
        (report([2]), "regression"),
        (report([1, 0]), "stalled"),
        ({**report([0]), "truncated": True}, "unknown"),
        (None, "invalid"),
    ],
)
def test_no_false_credit(value, effect):
    trace = state()
    first = trace.choose()
    trace.patch(MODULE, first, "return -1")
    assert trace.observe(first, value) == effect
    assert not trace.kept and trace.choose() != first


def test_changed_diagnostic_justifies_one_retry_only():
    trace = state()
    first = trace.choose()
    for i in range(2):
        trace.patch(MODULE, first, "return " + str(i))
        assert trace.observe(first, report([0, 1], "E   assert " + str(i))) == "stalled"
        assert (trace.choose() == first) == (i == 0)
    assert assertions("E  object at 0xabcdef") == assertions("E  object at 0xcafe")
    assert not trace.kept


@pytest.mark.parametrize(
    "rows",
    [
        ROWS[:2],
        ROWS + [ROWS[0]],
        [[NAMES[0], True, [3]], *ROWS[1:]],
        [*ROWS[:2], [NAMES[2], True, [True]]],
        None,
    ],
)
def test_bad_trace(rows):
    orig = report([0, 1])
    result = {**orig, "output": orig["output"] + "\nSEA_LINES " + json.dumps(rows)}
    assert parse_trace(result, measurement(orig), SOURCE) is None


def test_bad_body():
    first = state().choose()
    for body in ["return x - 1", "def other():\n    return 0", "if:", "pass\n'''"]:
        with pytest.raises(ValueError):
            first.replace(MODULE, body)
    assert not rank(SOURCE, [(NAMES[0], True, {3})])


def test_live_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "unit.py").write_text(SOURCE)
    (tmp_path / "test_unit.py").write_text("""from unit import up, down, unused
def test_up(): assert up(2)==3
def test_down(): assert down(1)==0
def test_zero(): assert unused(0)==0
""")
    ws = Workspace(tmp_path, tmp_path / ".sea", {"p": CHECK})
    ws.acceptance_snapshots = {}
    control = SessionControl()

    async def run():
        original = await ws.execute("check", {"name": "p"})
        expected = ws.file_digest("unit.py")

        async def measure():
            return await replay(
                ws, "p", MODULE, measurement(original), expected, control
            )

        trace = await measure()
        assert isinstance(trace, Impact), original
        for body in ("return x + 1", "return x - 1"):
            site = trace.choose()

            async def model(messages, schema, effort, body=body):
                assert schema == BodyEdit
                return BodyEdit(body=body)

            class Result:
                @staticmethod
                def model_validate(turn):
                    return turn["args"]

            candidate = await propose_body(
                model,
                MODULE,
                trace,
                site,
                Result,
                "low",
                "",
                {"task": "Correct the arithmetic."},
            )
            check = await ws.preview_candidate(
                "p", "unit.py", candidate["new"], expected=expected
            )
            confirm = await trace.confirm(
                ws, "p", MODULE, check, expected, control, candidate["new"]
            )
            assert confirm == (not check["ok"])
            assert trace.observe(site, check, confirmed=confirm) == "progress"
        assert check["ok"] and not ws.passed and not ws.changed
        assert (tmp_path / "unit.py").read_text() == SOURCE
        (tmp_path / "changed.py").write_text("different = True")
        assert await measure() is None
        ws.checks["p"] = [*CHECK, "-x"]
        assert await measure() is None

    asyncio.run(run())


def test_unconfirmed_partial_progress_is_discarded():
    trace = state()
    site = trace.choose()
    trace.patch(MODULE, site, "return x+1")
    assert trace.observe(site, report([1])) == "unknown"
    assert not trace.kept


def test_span_is_local():
    from src.harness.impact import SpanEdit

    body = "if x:\n    return 0\nreturn 1"
    assert (
        SpanEdit(first=2, last=2, code="return 3").apply(body)
        == "if x:\n    return 3\nreturn 1"
    )
    with pytest.raises(ValueError):
        SpanEdit(first=3, last=4, code="return 1").apply(body)


def test_same_size_replacement_does_not_confirm():
    result = report([1])
    rows = [[NAMES[0], True, [3]], ROWS[1], ["other.py::test_substitute", True, [9]]]
    log = {**result, "output": result["output"] + "\nSEA_LINES " + json.dumps(rows)}
    assert (
        parse_trace(log, measurement(result), SOURCE, expected_names=state().names)
        is False
    )


def test_real_swarm_composes_before_writing(tmp_path, monkeypatch):
    from test_swarm_graph import Script

    from src.coding.harness import CodingHarness
    from src.coding.workflows import automatic_swarm

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "unit.py"
    source = "# " + "padding " * 272 + "\n" + SOURCE
    path.write_text(source)
    (tmp_path / "test_unit.py").write_text("""from unit import up, down, unused
def test_up(): assert up(2)==3
def test_down(): assert down(1)==0
def test_zero(): assert unused(0)==0
""")
    proposals = []

    class Model(Script):
        def __init__(self):
            super().__init__([])
            self.config = {"action_protocol": "tools"}

        async def __call__(self, messages, schema, effort):
            if schema is BodyEdit:
                assert path.read_text() == source
                prompt = messages[-1]["content"]
                if not proposals:
                    assert "REPLACE BODY IN\ndef up" in prompt
                    body = "return x+1"
                else:
                    assert (
                        "REPLACE BODY IN\ndef down" in prompt and "return x+1" in prompt
                    )
                    body = "return x-1"
                proposals.append(body)
                return BodyEdit(body=body)
            if not proposals or path.read_text() == source:
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "unit"}}
                )
            return schema.model_validate({"action": "finish", "summary": "Done"})

    monkeypatch.setattr("src.coding.model.OpenRouterModel", Model)
    cfg = automatic_swarm(
        {
            "backend": "openrouter",
            "action_protocol": "tools",
            "planning": "adaptive",
            "model": "fixture",
            "required_checks": ["unit"],
            "checks": {"unit": CHECK},
            "max_turns": 9,
            "learn": False,
            "swarm_impact": True,
            "swarm_auto_check": True,
            "check_receipt": True,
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
    host = CodingHarness(tmp_path, model=Model(), config=cfg)
    result = asyncio.run(
        host.run("In unit.py fix up and down. Only edit unit.py. Verify with unit.")
    )
    assert proposals == ["return x+1", "return x-1"], (
        result["status"],
        result.get("stop_reason"),
    )
    assert result["checks_passed"] == ["unit"] and result["status"] == "done"


def test_bad_coordinates_do_not_exhaust_hypothesis():
    trace = state()
    site = trace.choose()
    trace.narrow = True
    assert trace.reject(site) == "body"
    assert trace.choose() == site and not trace.kept and not trace.attempted
    assert trace.reject(site) == "advance"
    assert trace.choose() != site


def test_data_dependency_and_unicode_literal_edit():
    import ast

    from src.harness.impact import LiteralEdit, LiteralSite

    src = """import re
цвет: object = re.compile(
    r'''one
        two''',
    re.X
)
def parse(value):
    return цвет.match(value)
"""
    module = Module("sample.py", src)
    panel = measurement(report([0]))
    trace = Impact(panel, rank(src, [(NAMES[0], False, {8})]))
    site = trace.choose()
    assert isinstance(site, LiteralSite) and site.name == "цвет"

    class Result:
        @staticmethod
        def model_validate(turn):
            return turn["args"]

    async def model(messages, schema, effort):
        assert schema is LiteralEdit and "STRING VALUE" in messages[-1]["content"]
        return LiteralEdit(value="three')\npass #")

    change = asyncio.run(
        propose_body(model, module, trace, site, Result, "low", "", {"task": "modify"})
    )
    tree = ast.parse(change["new"])
    assert len(tree.body) == 3 and tree.body[1].value.args[0].value == "three')\npass #"
    assert trace.observe(site, report([0])) == "stalled"
    assert trace.choose().name == "parse"


@pytest.mark.parametrize(
    "source",
    [
        "rule='abc'\ndef parse(rule):\n    return rule\n",
        "rule='abc'\ndef parse(x):\n    return x\n",
        "rule='abc'\nrule='def'\ndef parse(x):\n    return rule\n",
        "rule='abc'\ndef parse(x):\n    if x: return x\n    return rule\n",
    ],
)
def test_no_shadowed_ambiguous_or_unobserved_dependency(source):
    from src.harness.impact import LiteralSite

    sites = rank(source, [(NAMES[0], False, {3 if source.count("rule=") == 1 else 4})])
    assert sites and not any(isinstance(s, LiteralSite) for s in sites)
