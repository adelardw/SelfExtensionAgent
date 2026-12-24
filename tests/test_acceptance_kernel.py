import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_swarm_graph import Script, check, write
from test_unified_runtime import HELD_OUT, config, run

from src.coding.harness import CodingHarness, Workspace
from src.harness.acceptance import Evidence, Verdict, read_contract
from src.harness.module_edit import symbol_edit
from src.runtime import hitl

CHECK = {"unit": ["python3", "a.py"]}
SOURCE = "def inc(x): return x+1\n"
ACTIONS = [write("a", SOURCE), check("unit")]


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def test_complete_table():
    names = (
        "finished",
        "fresh",
        "registered",
        "independent",
        "disputed",
        "strict",
        "learning",
        "recovered",
    )
    outputs = []
    for n in range(256):
        state = Evidence(**{key: bool(n & (1 << bit)) for bit, key in enumerate(names)})
        verdict = state.decide()
        supported = n & 31 == 15
        assert (verdict == Verdict.REUSABLE) == (supported and n & 192 == 64)
        if state.strict:
            assert (verdict != Verdict.BLOCKED) == supported
        outputs.append("Verdict." + verdict.name.lower())
    if shutil.which("lean"):
        proof = (
            Path(__file__).resolve().parents[1]
            / "experiments/acceptance_kernel/Kernel.lean"
        )
        assert (
            subprocess.check_output(
                ["lean", "--run", str(proof)], text=True, timeout=60
            ).splitlines()
            == outputs
        )


def test_external_file(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    path = tmp_path / "cases.json"
    cases = {"a.py": {"function": "inc", "samples": HELD_OUT["a.py"].samples}}
    path.write_text(json.dumps(cases))
    refs = read_contract(path, root)
    result, _, model = run(
        root, "Create a.py", ACTIONS, CHECK, acceptance_references=refs, learn=False
    )
    assert result["completion"]["acceptance"] == "accepted"
    assert not result["completion"]["transferable"]
    assert "acceptance_contract" not in json.dumps(model.packets)
    with pytest.raises(ValueError):
        read_contract(path, tmp_path)
    for invalid in ["{}", '{"x":0,"x":1}', json.dumps({"../a.py": cases["a.py"]})]:
        path.write_text(invalid)
        with pytest.raises(ValueError):
            read_contract(path, root)


def test_incomplete_pauses_and_resume_cannot_drop_contract(tmp_path, monkeypatch):
    async def unavailable(*_):
        return None

    monkeypatch.setattr("src.harness.verification.differential", unavailable)
    r, engine, _ = run(
        tmp_path, "Create a.py", ACTIONS, CHECK, acceptance_references=HELD_OUT
    )
    assert r["status"] == "paused" and r["completion"]["acceptance"] == "blocked"
    assert r["completion"]["state"] == "acceptance_incomplete"
    state = json.loads((engine.workspace.directory / "state.json").read_text())
    assert state["status"] == "paused" and state["acceptance_contract"]
    other = CodingHarness(
        tmp_path,
        model=Script([]),
        config=config(checks=CHECK, required_checks=["unit"]),
    )
    with pytest.raises(ValueError, match="original acceptance"):
        asyncio.run(other.run("", session_id="unified", resume=True))


def test_registered_is_provisional(tmp_path):
    result, _, _ = run(tmp_path, "Create a.py", ACTIONS, CHECK)
    assert result["status"] == "done"
    assert result["completion"]["acceptance"] == "provisional"
    assert not result["completion"]["transferable"]
    assert any("Независимого" in w for w in result["warnings"])


def test_neighbor_edit_during_reference(tmp_path, monkeypatch):
    async def change(ws, *_):
        ws.path("b.py").write_text("value = 2")
        return True

    (tmp_path / "b.py").write_text("value = 1")
    monkeypatch.setattr("src.harness.verification.differential", change)
    result, _, _ = run(
        tmp_path,
        "Create a.py",
        ACTIONS,
        CHECK,
        acceptance_references=HELD_OUT,
        max_failed_checks=1,
    )
    assert result["status"] != "done" and not result["checks_passed"]
    assert result["completion"]["acceptance"] == "blocked"


@pytest.mark.parametrize(
    "flag",
    [
        {"truncated": True},
        {"denied": True},
        {"timed_out": True},
        {"exit_code": 1},
        {"ok": "yes"},
    ],
)
def test_bad_backend_cannot_grant_credit(tmp_path, flag):
    class Backend(Workspace):
        async def snapshot_check(self, *_, **kwargs):
            return {"ok": True, "output": "looks good", **flag}

    ws = Backend(tmp_path, tmp_path, CHECK)
    result = asyncio.run(ws.execute("check", {"name": "unit"}))
    assert not result["ok"] and not ws.passed and ws.verified_revision < 0


def test_symbol_edits():
    code = "import os\nx = 2\nclass C:\n    @staticmethod\n    def f(i): return i\n    def g(self): return 3\n"
    patch = "x = 12\n@staticmethod\ndef f(i):\n    return i+x"
    assert symbol_edit(code, patch) == code.replace("x = 2", "x = 12").replace(
        "f(i): return i", "f(i):\n        return i+x"
    )
    for bad in [
        "x=1\nx=2",
        "import sys",
        "def f(i): return 0",
        "def g(i): return 1",
        "x=5; y=4",
        "x = ",
    ]:
        with pytest.raises(ValueError):
            symbol_edit(code, bad)
    with pytest.raises(ValueError):
        symbol_edit(code + "def g(self): pass", "def g(self): return 1")


def test_complete_file_and_verbatim_methods():
    code = "import os\nclass C:\n    def f(self):\n        return 2\n    def g(self): return 3"
    new = code.replace("return 2", "return 4")
    assert symbol_edit(code, new) == new
    assert symbol_edit(code, "    def f(self):\n        return 4") == new
    for invalid in [
        new.replace("import os", "import sys"),
        new.replace("def g(self): return 3", ""),
        new.replace("f(self)", "f(self,x)"),
        new + "\nx = 2",
    ]:
        with pytest.raises(ValueError):
            symbol_edit(code, invalid)


def test_dependency_invalidates_retrieval(tmp_path):
    from src.coding.context import ExperienceStore

    dependency = tmp_path / "lib.py"
    dependency.write_text("x = 1")
    result, engine, _ = run(
        tmp_path, "Create a.py", ACTIONS, CHECK, acceptance_references=HELD_OUT
    )
    assert result["completion"]["acceptance"] == "reusable"
    store = ExperienceStore(tmp_path)
    assert store.retrieve("Create")
    assert not ExperienceStore(tmp_path, contract="other").current()
    inventory = engine.workspace.navigator.inventory()
    experience = [e for e in inventory if e["source"] == "experience"]
    assert experience and not ({"verified_tree", "contract"} & experience[0].keys())
    dependency.write_text("x = 2")
    assert not store.retrieve("Create")
    assert not any(
        e["source"] == "experience" for e in engine.workspace.navigator.inventory()
    )


def test_no_stale_acceptance_after_final_hook(tmp_path, monkeypatch):
    from src.coding.swarm_runtime import Runtime

    original = Runtime.stale
    calls = []

    def on_finish(runtime):
        calls.append(True)
        if len(calls) == 2:
            runtime.ws.path("extra.py").write_text("new = True")
        return original(runtime)

    monkeypatch.setattr(Runtime, "stale", on_finish)
    result, engine, _ = run(
        tmp_path, "Create a.py", ACTIONS, CHECK, acceptance_references=HELD_OUT
    )
    assert result["status"] == "paused"
    assert result["completion"]["state"] == "verification_stale"
    assert not result["checks_passed"]
    assert not (engine.workspace.directory.parent / "experience.json").exists()


def test_cli_acceptance_forwards_contract_only_to_engine(tmp_path, monkeypatch, capsys):
    from src.coding import cli, harness

    root = tmp_path / "workspace"
    root.mkdir()
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({"a.py": {"function": "inc", "samples": HELD_OUT["a.py"].samples}})
    )
    argv = [
        "Implement inc",
        "--root",
        str(root),
        "--auto",
        "--require-check",
        "pytest",
        "--swarm",
        "recursive",
        "--acceptance-file",
        str(path),
        "--json",
    ]
    seen = []

    class Stub:
        def __init__(self, base, *, config, acceptance_references):
            assert base == root and config["swarm_unified"]
            assert config["required_checks"] == ["pytest"]
            assert acceptance_references["a.py"].function == "inc"
            assert str(path) not in str(config)
            seen.append(True)

        async def run(self, query, **kwargs):
            assert query == "Implement inc"
            return {"status": "paused", "final_answer": "incomplete"}

    monkeypatch.setattr(harness, "CodingHarness", Stub)
    assert cli.main(argv) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "paused"
    path.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2 and seen == [True]


def test_archived_forks_and_outcomes():
    from experiments.acceptance_kernel.report import ROOT, summarize

    assert summarize() == json.loads((ROOT / "summary.json").read_text())
    strict = json.loads((ROOT / "strict.json").read_text())
    assert strict["verification_scope"] == "host_checked"
    assert strict["reference_events"] == ["match"]
    assert strict["acceptance"] == "accepted" and not strict["transferable"]
    assert strict["grades"] == [0, 0]
