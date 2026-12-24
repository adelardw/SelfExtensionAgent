import asyncio
import json

import pytest
from test_swarm_graph import Script, check, write

from src.coding.harness import CodingHarness, Workspace
from src.coding.swarm_runtime import examples, inferred_steps
from src.coding.workflows import automatic_swarm
from src.harness.verification import Reference
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


def config(**extra):
    return automatic_swarm(
        {
            "model": "tiny",
            "planning": "adaptive",
            "max_turns": 12,
            "learn": True,
            "orchestration": {
                "enabled": True,
                "local_slots": 1,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 16,
                    "integration_calls": 6,
                },
            },
            **extra,
        }
    )


def test_defaults_and_opt_out():
    assert config() == config(swarm_policy="recursive", swarm_search="adaptive")
    assert not config(swarm_unified=False)["swarm_unified"]
    assert "swarm_unified" not in config(swarm_search="off")
    assert "swarm_unified" not in config(swarm_search="flat")
    assert "interactive_swarm" not in config(orchestration={"enabled": False})


def project(root):
    (root / "test_a.py").write_text("from a import a\nassert a() == 1\n")
    (root / "test_b.py").write_text("from b import b\nassert b() == 2\n")
    (root / "a.py").write_text("def a(): return 1\n")
    (root / "b.py").write_text("from a import a\ndef b(): return a()+1\n")
    return {"a": ["python3", "test_a.py"], "b": ["python3", "test_b.py"]}


def test_infer_and_abstain(tmp_path):
    checks = project(tmp_path)
    ws = Workspace(tmp_path, tmp_path, checks)
    assert inferred_steps(ws, checks, "")["b"]["needs"] == ["a"]
    (tmp_path / "a.py").write_text("import b")
    assert inferred_steps(ws, checks, "") == {}
    (tmp_path / "test_b.py").write_text("import a")
    assert inferred_steps(ws, checks, "") == {}
    ws.checks["b"] = ["python3", "-c", "import b"]
    assert inferred_steps(ws, checks, "") == {}


def run(root, task, actions, checks, factory=Workspace, **extra):
    model = Script(actions)
    refs = extra.pop("acceptance_references", None)
    cfg = config(checks=checks, required_checks=list(checks), **extra)
    engine = CodingHarness(
        root,
        model=model,
        config=cfg,
        workspace_factory=factory,
        acceptance_references=refs,
    )
    result = asyncio.run(engine.run(task, session_id="unified"))
    assert (
        json.loads((engine.workspace.directory / "swarm-runtime.json").read_text())
        == result["swarm_runtime"]
    )
    return result, engine, model


def test_discovered_hierarchy(tmp_path):
    checks = project(tmp_path)
    result, engine, _model = run(
        tmp_path,
        "Verify both Python modules a.py and b.py",
        [check("a"), check("b")],
        checks,
    )
    report = result["swarm_runtime"]
    assert (
        report["plan_source"] == "imports"
        and report["hierarchy"]
        and report["recovery_chain"]
    )
    assert "swarm_steps" not in engine.base_config
    assert result["checks_passed"] == ["a", "b"] and result["status"] == "done"


def test_late_check_no_auto_grant(tmp_path):
    result, engine, _model = run(
        tmp_path,
        "Create a.py and test it",
        [
            write("a", "def a(): return 1\n"),
            ("register_check", {"name": "demo", "argv": ["python3", "a.py"]}),
            check("demo"),
        ],
        {},
    )
    assert result["status"] == "done"
    assert result["required_checks"] == []
    report = result["swarm_runtime"]
    assert report["search"] and [
        e["reason"] for e in report["events"] if e["action"] == "check"
    ] == ["actor"]
    assert result["completion"]["verification_scope"] == "self_checked"
    assert not result["completion"]["transferable"]
    assert not (engine.workspace.directory.parent / "lessons.json").exists()


HELD_OUT = {"a.py": Reference("inc", (([0], 1), ([1], 2), ([-1], 0)))}


def test_reject_false_green_then_repair(tmp_path):
    bad = "def inc(x): return 1\n"
    good = "def inc(x): return x+1\n"
    result, engine, _model = run(
        tmp_path,
        "Create a.py with inc(x) returning x plus one",
        [
            write("a", bad),
            check("unit"),
            ("edit", {"path": "a.py", "old": bad, "new": good}),
            check("unit"),
        ],
        {"unit": ["python3", "a.py"]},
        acceptance_references=HELD_OUT,
        max_delegates=0,
    )
    assert result["status"] == "done"
    assert [
        e["reason"]
        for e in result["swarm_runtime"]["events"]
        if e["action"] == "reference"
    ] == ["conflict", "match"]
    assert result["completion"]["transferable"]
    assert (engine.workspace.directory.parent / "experience.json").exists()


def test_literals():
    task = "Implement a.py\n>>> inc(0)\n1\n>>> inc(1)\n2\n>>> inc(-1)\n0"
    assert examples(task) == HELD_OUT
    assert not examples(task.replace("inc(0)", "inc(open('bad'))"))
    assert not examples(task + "\nAlso b.py")


@pytest.mark.parametrize("auto_check", [True, False])
def test_check_dispatch(tmp_path, auto_check):
    actions = [write("a", "print(1)\n")]
    if not auto_check:
        actions.append(check("unit"))
    result, engine, model = run(
        tmp_path,
        "Create a.py and run unit",
        actions,
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        bounded_build=True,
        swarm_auto_check=auto_check,
    )
    assert result["status"] == "done"
    assert result["completion"]["verification_scope"] == "registered_only"
    assert result["completion"]["transferable"] is False
    assert len(model.packets) == 3 - int(auto_check)
    assert not (engine.workspace.directory.parent / "experience.json").exists()


def test_explicit_task_examples(tmp_path):
    task = "Implement a.py\n>>> inc(0)\n1\n>>> inc(1)\n2\n>>> inc(-1)\n0"
    result, _, _ = run(
        tmp_path,
        task,
        [write("a", "def inc(x): return 1\n"), check("unit")],
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        max_failed_checks=1,
    )
    assert result["status"] != "done"
    assert result["swarm_runtime"]["reference_conflicts"] == 1


def test_invalidation(tmp_path):
    from src.coding.context import ExperienceStore

    result, _, _ = run(
        tmp_path,
        "Implement a.py",
        [write("a", "def inc(x): return x+1\n"), check("unit")],
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        acceptance_references=HELD_OUT,
    )
    assert result["completion"]["transferable"]
    store = ExperienceStore(tmp_path)
    assert store.valid(store.items[0])
    (tmp_path / "a.py").write_text("def inc(x): return x")
    assert not store.valid(store.items[0])


def test_reference_unavailable(tmp_path, monkeypatch):
    async def unavailable(*_):
        return None

    monkeypatch.setattr("src.harness.verification.differential", unavailable)
    result, engine, _ = run(
        tmp_path,
        "Create a.py",
        [write("a", "def inc(x): return x\n"), check("unit")],
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        acceptance_references=HELD_OUT,
    )
    assert result["completion"]["disputed"] and not result["completion"]["transferable"]
    assert not (engine.workspace.directory.parent / "experience.json").exists()


def test_reference_race(tmp_path, monkeypatch):
    async def race(ws, *_):
        ws.path("a.py").write_text("def inc(x): return 42")
        return True

    monkeypatch.setattr("src.harness.verification.differential", race)
    result, _, _ = run(
        tmp_path,
        "Implement a.py",
        [write("a", "def inc(x): return x+1\n"), check("unit")],
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        max_failed_checks=1,
        acceptance_references=HELD_OUT,
    )
    assert result["status"] != "done" and not result["checks_passed"]
    assert any(e["reason"] == "stale" for e in result["swarm_runtime"]["events"])


def test_dag_execution_final_revision(tmp_path):
    checks = project(tmp_path)
    (tmp_path / "a.py").unlink()
    (tmp_path / "b.py").unlink()
    result, _, model = run(
        tmp_path,
        "Implement a.py and b.py and test both",
        [
            write("a", "def a(): return 1\n"),
            write("b", "from a import a\ndef b(): return a()+1\n"),
        ],
        checks,
        max_delegates=0,
    )
    assert result["status"] == "done"
    events = result["swarm_runtime"]["events"]
    assert [(e["check"], e["revision"]) for e in events if e["action"] == "check"] == [
        ("a", 1),
        ("a", 2),
        ("b", 2),
    ]
    assert len(model.packets) == 3


def test_controlled_handoff_trace():
    from types import SimpleNamespace

    from src.coding.swarm_runtime import Runtime

    owner = SimpleNamespace(config={}, acceptance_references={})
    rt = Runtime(
        owner,
        SimpleNamespace(checks={}, verifier_tools=set()),
        "",
        set(),
        set(),
        resume=False,
    )
    search = SimpleNamespace(
        trace=[
            {"kind": "exchange-input", "actor": "child", "source": "main"},
            {"kind": "exchange-input", "actor": "cancelled", "source": "child"},
            {"kind": "branch-return", "actor": "child"},
        ]
    )
    metrics = rt.outcomes(search, "unverified")
    assert metrics["prepared_edges"] == 2 and metrics["returned_edges"] == 1


def test_later_refutation_revokes_experience(tmp_path):
    from src.coding.context import ExperienceStore

    result, _, _ = run(
        tmp_path,
        "Create a.py",
        [write("a", "def inc(x): return x+1\n"), check("unit")],
        {"unit": ["python3", "a.py"]},
        max_delegates=0,
        acceptance_references=HELD_OUT,
    )
    assert result["completion"]["transferable"]
    other = {"a.py": Reference("inc", (([1], 2), ([0], 1), ([42], 0)))}
    model = Script([check("unit")])
    engine = CodingHarness(
        tmp_path,
        model=model,
        config=config(
            checks={"unit": ["python3", "a.py"]},
            max_delegates=0,
            max_failed_checks=1,
            required_checks=["unit"],
        ),
        acceptance_references=other,
    )
    r = asyncio.run(engine.run("Check a.py", session_id="followup"))
    assert r["status"] != "done"
    store = ExperienceStore(tmp_path)
    assert store.items[0]["revoked"] == "reference_conflict"
    assert not store.valid(store.items[0])


def test_module_drafts_run_under_scoped_checks(tmp_path):
    from src.coding.budget import budget_for
    from src.coding.swarm_search import Draft

    checks = project(tmp_path)
    (tmp_path / "a.py").unlink()
    (tmp_path / "b.py").unlink()
    cfg = config(
        checks=checks,
        required_checks=list(checks),
        swarm_evolution=False,
        swarm_module_drafts=True,
    )

    class Modules(Script):
        async def __call__(self, messages, schema, effort):
            if schema is Draft:
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                target = json.loads(messages[-1]["content"])["file"]
                return Draft(
                    content={
                        "a.py": "def a(): return 1",
                        "b.py": "from a import a\ndef b(): return a()+1",
                    }[target]
                )
            return await super().__call__(messages, schema, effort)

    engine = CodingHarness(tmp_path, model=Modules([]), config=cfg)
    result = asyncio.run(
        engine.run("Implement a.py with a() and b.py with b() that imports a.")
    )
    assert [
        r["check"] for r in result["swarm_runtime"]["events"] if r["action"] == "draft"
    ] == ["a", "b"]
    assert result["checks_passed"] == ["a", "b"] and result["status"] == "done"
    assert not result["completion"]["transferable"]


def test_interpreter_is_local_handle(tmp_path):
    import sys

    ws = Workspace(tmp_path, tmp_path, {})
    handle = asyncio.run(ws.overview())["runtime"]["python"]
    result = asyncio.run(ws.command([handle, "-c", "print(42)"]))
    assert result["ok"] and result["output"].strip() == "42"
    assert sys.executable not in result["command"] and handle == "@sea-python"


@pytest.mark.parametrize("valid", [True, False])
def test_probe_with_prior_module(tmp_path, valid):
    (tmp_path / "test_base.py").write_text(
        "from base import copy_rows\nassert copy_rows([1])==[1]"
    )
    (tmp_path / "test_reduce.py").write_text(
        "from reduce import count\nassert count([1,2])==2"
    )
    checks = {
        "base": ["python3", "test_base.py"],
        "reduce": ["python3", "test_reduce.py"],
    }
    source = (
        "from base import copy_rows\ndef count(rows):\n    seen=copy_rows(rows)\n    return len("
        + ("seen" if valid else "list(rows)")
        + ")"
    )
    result, _, _ = run(
        tmp_path,
        "Create base.py and reduce.py. Implement copy_rows(rows) and count(rows). rows is a one-pass iterable.",
        [
            write("base", "def copy_rows(rows): return list(rows)"),
            write("reduce", source),
        ],
        checks,
        max_failed_checks=1,
        max_delegates=1,
        orchestration={
            "enabled": True,
            "local_slots": 1,
            "max_nodes": 1,
            "allocation": {
                "enabled": True,
                "max_model_calls": 8,
                "integration_calls": 6,
            },
        },
    )
    assert any(
        e["kind"] == "representation-probe"
        and e["check"] == "reduce"
        and e["consistent"] == valid
        for e in result["swarm_search"]
    )
    assert (result["status"] == "done") == valid


@pytest.mark.parametrize(
    "task",
    [
        "count(rows). rows is not a one-pass iterable.",
        "count(items). rows is a one-pass iterable.",
        "count(rows). rows is a list.",
        "count(rows). count(x). rows is a one-pass iterable.",
    ],
)
def test_no_speculative_veto(tmp_path, task):
    from src.harness.representation_runtime import fixture_probe

    (tmp_path / "test_reduce.py").write_text(
        "from reduce import count\nassert count([1,2])==2"
    )
    ws = Workspace(tmp_path, tmp_path, {})
    assert not fixture_probe(
        ws, {"outputs": ["reduce.py"], "inputs": ["test_reduce.py"]}, task
    )
