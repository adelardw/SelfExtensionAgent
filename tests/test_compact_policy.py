import pytest
from test_swarm_graph import Lab, Script, run

from src.coding.budget import budget_for
from src.coding.supervisor import _active
from src.coding.swarm_search import Draft
from src.harness.direct_build import target
from src.runtime import hitl

TASK = "Create calc.py. Implement count.\nfrom calc import count\nassert count([3])==1"


@pytest.mark.parametrize(
    "bad",
    ["../calc.py", "test_calc.py", "__init__.py", "another.py", "calc.py and other.py"],
)
def test_decline_other_targets(bad):
    assert not target(TASK.replace("calc.py", bad), {"unit"})


def test_require_contract():
    assert not target(TASK, {"unit", "more"})
    assert not target(TASK.replace("assert", "pass #"), {"unit"})
    assert target(TASK, {"unit"}).entry == "count"
    assert target(TASK.replace("Create", "Создай"), {"unit"}).path == "calc.py"
    assert not target(TASK.replace("calc", "Test_calc"), {"unit"})


@pytest.mark.parametrize("valid", [True, False])
def test_direct_scope(tmp_path, monkeypatch, valid):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    checks = []

    async def public(self, name, network=False):
        checks.append(self.revision)
        return {"ok": True, "output": "passed", "exit_code": 0}

    monkeypatch.setattr(Lab, "snapshot_check", public)

    class Direct(Script):
        calls = 0

        async def __call__(self, messages, schema, effort):
            if schema is Draft and _active.get() == "main":
                self.calls += 1
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return Draft(
                    content="def count(x): return len(x)"
                    if valid
                    else "def other(): pass"
                )
            return await super().__call__(messages, schema, effort)

    model = Direct([])
    engine, result = run(
        tmp_path,
        model,
        ["unit"],
        TASK,
        swarm_policy="recursive",
        swarm_direct_build=True,
        bounded_build=True,
        check_receipt=True,
    )
    assert model.calls == 1
    assert (tmp_path / "calc.py").exists() == valid
    if valid:
        assert checks == [1] and engine.workspace.passed == {"unit"}
        assert result["status"] == "done"
    else:
        assert not checks and result["status"] != "done"
