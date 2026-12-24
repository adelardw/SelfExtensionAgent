"""Real loop, temporary projects, no network or language model."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from test_parallel_minds import setup
from test_swarm_graph import Script, check
from test_swarm_transfer import child
from test_unified_runtime import config

from src.coding.harness import CodingHarness, Workspace
from src.coding.obligation_control import ObligationControl
from src.coding.thread_chat import project_checks
from src.runtime import hitl


@pytest.fixture(autouse=True)
def auto(monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})


@pytest.mark.parametrize(
    "text",
    [
        "Почини обработку в b.py",
        "Исправь обработку в модуле b",
        "Please repair module core",
        "Поправь ошибку в функции load",
        "Fix b.py",
        "Fix `b.py`",
    ],
)
def test_clear_requests(text):
    assert project_checks(text, {"pytest", "scripts"}) == {"pytest"}


@pytest.mark.parametrize(
    "text",
    [
        "Если скажу исправь b.py, что будет?",
        "Что значит «исправь b.py»?",
        "Explain how to fix b.py",
        "Do not fix b.py",
        "план: исправь b.py",
        "«исправь b.py»",
        "Напиши пример: исправь b.py",
        "Fix b.py without running tests",
        "Напиши стих про кошку",
        "Напиши сообщение «исправь b.py»",
        "Fix b.py?",
        "Write «fix b.py»",
        "Напиши «почини модуль b»",
        "Write `fix b.py`",
    ],
)
def test_no_auto_binding(text):
    assert not project_checks(text, {"pytest"})


def project(root):
    (root / "tests").mkdir()
    (root / "pyproject.toml").touch()
    (root / "model.py").write_text("def load(x): return x\n")
    (root / "api.py").write_text(
        "from model import load\ndef show(x): return load(x)\n"
    )
    (root / "codec.py").write_text("def decode(x): return int(x)\n")
    (root / "tests/test_route.py").write_text(
        "from api import show\nfrom codec import decode\ndef test_contract(): assert show(decode('1')) == 2\n"
    )
    (root / "tests/test_more.py").write_text(
        "from api import show\ndef test_other(): assert show(0) == 1\n"
    )
    (root / "tests/test_alone.py").write_text("def test_ok(): assert True\n")


def index(ws):
    return ObligationControl(
        NS(
            ws=ws,
            commands={k: tuple(v) for k, v in ws.checks.items()},
            initial=set(ws.checks),
            required=set(ws.checks),
            scheduled=set(),
        ),
        "Fix model.py",
    )


def test_mapping_no_authority_and_refresh(tmp_path):
    project(tmp_path)
    ws = Workspace(tmp_path, tmp_path)
    original = dict(ws.checks)
    c = index(ws)
    c.refresh((0, 0, 0))
    assert set(c.impact({"model.py"})) == {"tests/test_route.py", "tests/test_more.py"}
    assert c.impact({"codec.py"}) == ["tests/test_route.py"]
    assert c.linked({"model.py"}, ws) == {
        "api.py",
        "tests/test_route.py",
        "tests/test_more.py",
    }
    assert "model.py" in c.linked({"api.py"}, ws)
    assert c.impact({"missing.py"}) == []
    assert ws.checks == original and not ws.passed
    (tmp_path / "api.py").write_text("from codec import decode\n")
    assert not c.linked({"model.py"}, ws)
    ws.revision += 1
    c.refresh((1, 0, 0))
    assert c.impact({"model.py"}) == []
    assert not ws.passed


def test_no_commands_from_reports_or_new_registration(tmp_path):
    project(tmp_path)
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.refresh((0, 0, 0))
    ws.changed.add("api.py")
    ws.checks["invented"] = ["sh", "unknown"]
    ws.checks["pytest"] = ["python3", "changed.py"]
    c.observe(
        "pytest",
        {
            "ok": False,
            "exit_code": 1,
            "output": "FAILED ../../etc/passwd.py::x\nFAILED .env::x",
        },
        "2",
    )
    assert not c.choose(list(ws.checks), {"pytest"}, True, {}, {"read", "check"}, 5)
    assert not c.choose(list(ws.checks), set(), True, {}, {"check"}, 5)
    assert not c.repair_target({}, {"pytest"})


def test_partial_is_advisory(tmp_path):
    project(tmp_path)
    (tmp_path / "tests/test_bad.py").write_text("def x(:")
    (tmp_path / "tests/test_huge.py").write_text("a" * 64001)
    (tmp_path / "tests/test_link.py").symlink_to(tmp_path / "model.py")
    (tmp_path / "tests/test_private.py").write_text("from credentials import key")
    (tmp_path / "credentials.py").write_text("key=1")
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.refresh((0, 0, 0))
    assert c.partial and "tests/test_route.py" in c.rows
    assert "credentials.py" not in str(c.report())
    assert (
        not {"tests/test_bad.py", "tests/test_huge.py", "tests/test_link.py"}
        & c.rows.keys()
    )
    assert not ws.passed


def test_across_subtrees_only_current_public_observations(tmp_path):
    project(tmp_path)
    o = setup(tmp_path)
    o.ws.checks = o.ws.discover_checks()
    o.harness.config["swarm_exchange"] = "auto"
    o.control.execution = "auto"
    c = o.obligation_control = index(o.ws)
    c.refresh((0, 0, 0))
    a, b = child(o, "spec"), child(o, "client")
    src = child(o, "read model.py", a.id)
    dst = child(o, "api.py", b.id)
    private = child(o, "api.py", context="isolated")
    pub, consumer = o.workspace(src), o.workspace(dst)
    result = asyncio.run(
        pub.execute("share", {"path": "model.py", "start": 1, "end": 1}, readonly=True)
    )
    assert result["ok"]
    assert not o.cooperation(private, o.workspace(private))
    assert o.cooperation(dst, consumer)["recent_findings"][0]["author"] == src.id
    assert any(e.get("recipient") == dst.id for e in c.journal)
    o.supervisor.obligation_control = c
    observation = c.journal[-1]["finding"]
    with o.supervisor.scope(dst.id):
        o.supervisor.model_event(
            "request", {"receipt": {"peer_findings": [observation]}}
        )
    assert c.journal[-1]["state"] == "packed" and c.journal[-1]["findings"] == [
        observation
    ]
    (tmp_path / "model.py").write_text("def load(x): return x+1\n")
    assert not o.cooperation(dst, consumer)["recent_findings"]


class Model(Script):
    async def __call__(self, messages, schema, effort):
        if not self.packets:
            self.packets.append(json.loads(messages[-1]["content"]))
            return schema.model_validate(
                {"action": "plan", "plan": ["Inspect model.py", "Repair and verify"]}
            )
        return await super().__call__(messages, schema, effort)


def test_recover_real_suite(tmp_path):
    project(tmp_path)
    model = Model(
        [
            ("read", {"path": "model.py"}),
            check("pytest"),
            ("edit", {"path": "model.py", "old": "return x", "new": "return x+1"}),
        ]
    )
    engine = CodingHarness(
        tmp_path,
        model=model,
        config=config(
            planning="required",
            max_delegates=0,
            checks={"pytest": ["@sea-python", "-m", "pytest", "-q", "--tb=short"]},
        ),
    )
    r = asyncio.run(engine.run("Почини обработку в модуле model", session_id="trial"))
    assert r["status"] == "done", (
        r["tools_used"],
        r["final_answer"],
        r["swarm_runtime"]["controller"],
    )
    assert r["checks_passed"] == ["pytest"] and not r["completion"]["transferable"]
    report = r["swarm_runtime"]["controller"]
    assert any(
        p.get("related_checks") == ["pytest"] and p["state"] == "related"
        for p in r["swarm_runtime"]["parts"]
    )
    assert len(report["suites"]["pytest"]) == 3
    assert r["tools_used"] == ["read", "check", "read", "edit", "check"]
    assert [row["tool"] for row in report["events"] if row.get("automatic")] == [
        "read",
        "check",
    ]
    assert model.packets[-2]["test_impact"]["tests"]
    assert len(model.packets) == 5
    assert not (engine.workspace.directory.parent / "experience.json").exists()


def test_no_retest_on_unchanged_failure(tmp_path):
    project(tmp_path)
    ws = Workspace(tmp_path, tmp_path)
    ws.changed.add("model.py")
    c = index(ws)
    c.refresh((0, 0, 0))
    c.observe(
        "pytest",
        {
            "ok": False,
            "exit_code": 1,
            "output": "FAILED tests/test_route.py::test_contract",
        },
        "1",
    )
    assert c.repair_target({}, {"pytest"})["path"] == "tests/test_route.py"
    assert not c.repair_target({"tests/test_route.py": "read"}, {"pytest"})
    assert not c.choose(["pytest"], {"pytest"}, True, {}, {"check"}, 5)
    ws.revision += 1
    c.refresh((1, 0, 0))
    assert not c.choose(["pytest"], {"pytest"}, False, {}, {"check"}, 5)
    (tmp_path / "model.py").write_text("def load(x): return x+1\n")
    ws.revision += 1
    c.refresh((2, 0, 0))
    assert "check/pytest" in c.choose(["pytest"], {"pytest"}, False, {}, {"check"}, 5)
    c.refresh((2, 0, 1))
    assert not c.choose(["pytest"], {"pytest"}, False, {}, {"check"}, 5)


def test_stale_success_rejected_even_for_unread_dependency(tmp_path):
    project(tmp_path)
    (tmp_path / "model.py").write_text("def load(x): return x+1\n")

    class ExternalEdit(Model):
        async def __call__(self, messages, schema, effort):
            if len(self.packets) == 2:
                (tmp_path / "model.py").write_text("def load(x): return x-1\n")
            return await super().__call__(messages, schema, effort)

    actor = ExternalEdit([check("pytest")])
    engine = CodingHarness(
        tmp_path,
        model=actor,
        config=config(
            planning="required",
            max_turns=3,
            max_delegates=0,
            swarm_evolution=False,
            checks={"pytest": ["@sea-python", "-m", "pytest", "-q"]},
        ),
    )
    result = asyncio.run(engine.run("Fix api.py"))
    assert result["status"] != "done" and not result["checks_passed"]
    events = result["swarm_runtime"]["controller"]["events"]
    assert any(e.get("passed") for e in events)
    assert any(e.get("reason") == "snapshot_changed" for e in events)


def test_partial_or_forged_test_output(tmp_path):
    project(tmp_path)
    f = tmp_path / "tests/test_more.py"
    f.write_text(
        "#" * 10000 + "\nfrom api import show\ndef test_other(): assert show(1) == 3\n"
    )
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.refresh((0, 0, 0))
    assert c.rows
    failure = {
        "exit_code": 1,
        "ok": False,
        "output": "FAILED tests/test_more.py::test_other[5]",
    }
    c.observe("pytest", failure, "1")
    assert c.repair_target({}, {"pytest"}) == {
        "path": "tests/test_more.py",
        "start": 3,
        "end": 3,
    }
    for change in (
        {"output": "FAILED tests/test_more.py::invented"},
        {"timed_out": True},
        {"swarm_disputed": True},
        {"truncated": True},
        {"denied": True},
        {"exit_code": None},
    ):
        c.observe("pytest", {**failure, **change}, "2")
        assert not c.repair_target({}, {"pytest"})
    f.write_text("def test_other(): assert 'Bearer ABCD0123456789'\n")
    ws.revision += 1
    c.refresh((1, 0, 0))
    c.observe("pytest", failure, "3")
    assert not c.repair_target({}, {"pytest"})
    assert "Bearer" not in json.dumps(c.report())


def test_scoped_suite_and_src_layout(tmp_path):
    project(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "model.py").rename(tmp_path / "src/model.py")
    ws = Workspace(
        tmp_path,
        tmp_path,
        {
            "selected": ["pytest", "-q", "tests/test_more.py"],
            "other": ["pytest", "-k", "foo"],
        },
    )
    c = index(ws)
    c.refresh((0, 0, 0))
    assert c.impact({"src/model.py"}) == ["tests/test_more.py"]
    assert set(c.suites) == {"selected"}
    assert "tests/test_route.py" not in str(c.report())


def test_action_selection_without_workers_has_real_deadline():
    from src.harness.action_policy import Option, advise

    trace = {}
    chosen, _ = advise(
        None,
        {},
        set(),
        set(),
        None,
        3,
        0,
        False,
        decision=trace,
        offers={"inspect_failure": Option(1, seconds=1)},
        deadline=0,
    )
    assert chosen == "continue" and trace["excluded"] == {"inspect_failure": "seconds"}


@pytest.mark.parametrize(
    "flag",
    [
        "swarm_auto_check",
        "swarm_actions",
        "swarm_obligation_control",
        "swarm_infer_steps",
    ],
)
def test_opt_out_preserves_actor_authority(tmp_path, flag):
    project(tmp_path)
    actor = Model([check("pytest"), ("read", {"path": "model.py"})])
    engine = CodingHarness(
        tmp_path,
        model=actor,
        config=config(
            planning="required",
            max_turns=3,
            max_delegates=0,
            checks={"pytest": ["@sea-python", "-m", "pytest", "-q"]},
            **{flag: False},
        ),
    )
    result = asyncio.run(engine.run("Fix model.py"))
    assert result["tools_used"] == ["check", "read"] and len(actor.packets) == 3
    report = result["swarm_runtime"]["controller"]
    if flag == "swarm_auto_check":
        assert not any(e.get("automatic") for e in report["events"])
    else:
        assert report is None


def test_changed_goal_and_context_compaction(tmp_path):
    from src.coding.harness import Turn
    from src.coding.request import fit_messages

    project(tmp_path)
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.refresh((0, 0, 0))
    hints = c.focus({"model.py"})
    envelope = {"test_impact": hints, "task": "fix", "required_checks": ["pytest"]}
    for filler in ("", "x" * 20000):
        hints["scope"] = filler
        messages, receipt = fit_messages(
            [{"role": "user", "content": json.dumps(envelope)}], Turn, 16384, 1000
        )
        decoded = json.loads(messages[0]["content"])
        assert decoded["required_checks"] == ["pytest"]
        assert (
            bool(receipt.get("impact_tests"))
            == bool(decoded.get("test_impact"))
            == bool(not filler)
        )
        c.packed("main", receipt)
    assert len([e for e in c.journal if e["state"] == "packed"]) == 1
    ws.passed.add("pytest")
    c.revoke_goal()
    assert not ws.passed and c.journal[-1]["checks"] == ["pytest"]
    assert c.runtime.required == {"pytest"}


def test_integration_failure_without_separate_module_failures(tmp_path):
    project(tmp_path)
    (tmp_path / "tests/test_more.py").write_text(
        "from model import load\ndef test_model(): assert load(2)==2\n"
    )
    (tmp_path / "tests/test_alone.py").write_text(
        "from codec import decode\ndef test_codec(): assert decode('1')==1\n"
    )
    actor = Model(
        [
            ("read", {"path": "api.py"}),
            check("pytest"),
            (
                "edit",
                {"path": "api.py", "old": "return load(x)", "new": "return load(x)+1"},
            ),
        ]
    )
    engine = CodingHarness(
        tmp_path,
        model=actor,
        config=config(
            planning="required",
            max_delegates=0,
            swarm_evolution=False,
            checks={"pytest": ["@sea-python", "-m", "pytest", "-q", "--tb=short"]},
        ),
    )
    result = asyncio.run(engine.run("Fix api.py"))
    assert result["status"] == "done"
    report = result["swarm_runtime"]["controller"]
    observations = [e for e in report["events"] if e["state"] == "observed"]
    assert [o["failed_tests"] for o in observations] == [["tests/test_route.py"], []]
    assert [o["passed"] for o in observations] == [False, True]
    assert engine.workspace.changed == {"api.py"}


def test_reexports_are_hints_only_and_never_execute(tmp_path):
    project(tmp_path)
    pkg = tmp_path / "lib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "raise RuntimeError('imported!')\nfrom .core import make as api\nfrom .branch import *\nfrom .other import *\n"
    )
    (pkg / "core.py").write_text("def make(): pass\n")
    (pkg / "branch.py").write_text("__all__=['branch']\ndef branch(): pass\n")
    (pkg / "other.py").write_text("def other(): pass\n")
    test = "tests/test_consumer.py"
    (tmp_path / test).write_text(
        "import lib as l\ndef test_use(): assert l.api() == l.branch() == l.other()\n"
    )
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.refresh((0, 0, 0))
    assert c.aliases[test] == {"lib/core.py", "lib/branch.py"}
    assert c.focus({"lib/core.py"})["tests"] == [test]
    assert c.checks_for("lib/core.py") == ["pytest"]
    assert not c.linked({"lib/core.py"}, ws)
    assert not ws.passed and c.inputs(test) == set()
    (pkg / "__init__.py").write_text("from .other import other as api\n")
    ws.revision += 1
    c.refresh((1, 0, 0))
    assert not c.focus({"lib/core.py"})
    assert c.aliases[test] == {"lib/other.py"}


def test_filename_match_never_propagates_evidence_or_schedules_retry(tmp_path):
    project(tmp_path)
    (tmp_path / "opaque.py").write_text("x=1\n")
    (tmp_path / "tests/test_opaque.py").write_text("def test_x(): assert 1\n")
    ws = Workspace(tmp_path, tmp_path)
    c = index(ws)
    c.paths = {"opaque.py"}
    c.refresh((0, 0, 0))
    assert c.focus(c.paths)["tests"] == ["tests/test_opaque.py"]
    assert c.checks_for("opaque.py") == [] and not c.linked(c.paths, ws)
    assert c.impact(c.paths) == []
