"""Trace registration before any edits. No LLM, web, or project commands.

Run from repository root with python -m experiments.architecture_review.audit
"""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.runtime import hitl


class Planner:
    calls = 0

    def usage(self):
        return {"calls": self.calls, "tokens": 0}

    def account(self):
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        self.calls += 1

    async def __call__(self, messages, schema, effort):
        self.account()
        return schema.model_validate(
            {"action": "plan", "plan": ["Inspect", "Implement", "Verify"]}
        )


async def probe(task, registration="auto", planning=None, mode="auto"):
    with TemporaryDirectory() as tmp, patch.object(hitl, "_work_mode", {"": mode}):
        root = Path(tmp).resolve()
        (root / "pyproject.toml").touch()
        (root / "tests").mkdir()
        (root / "a.py").write_text("def a(): return 1\n")
        (root / "b.py").write_text("from a import a\ndef b(): return a()+1\n")
        checks = {}
        for module, expected in (("a", 1), ("b", 2)):
            test = f"tests/test_{module}.py"
            (root / test).write_text(
                f"from {module} import {module}\n"
                f"def test_result(): assert {module}() == {expected}\n"
            )
            checks[module] = ["python3", "-m", "pytest", "-q", test]
        model = Planner()
        engine = CodingHarness(root, model=model)
        engine.base_config.update(max_turns=1)
        if planning:
            engine.base_config.update(planning=planning)
        if registration == "split":
            engine.base_config.update(checks=checks, required_checks=sorted(checks))
        if registration == "suite":
            engine.base_config.update(required_checks=["pytest"])
        result = await engine.run(task, session_id="audit", execution="auto")
        report = result["swarm_runtime"]
        assert model.calls == 1
        return {
            "task": task,
            "mode": mode,
            "registration": registration,
            "planning": engine.planning,
            "available": sorted(engine.workspace.checks),
            "required": engine.config["required_checks"],
            **{
                k: report[k]
                for k in (
                    "search",
                    "plan_source",
                    "hierarchy",
                    "recovery_chain",
                    "reference",
                )
            },
        }


async def audit():
    task = "Исправь обработку в b.py"
    return [
        await probe(task),
        await probe("Почини обработку в b.py"),
        await probe("Исправь обработку в модуле b"),
        await probe("Как устроен b.py?"),
        await probe("Что значит «исправь b.py»?"),
        await probe(task, mode="auto-accept"),
        await probe(task, planning="adaptive"),
        await probe(task, registration="suite"),
        await probe(task, registration="split"),
        await probe(task, registration="split", planning="adaptive"),
    ]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(audit()), indent=2, ensure_ascii=False))
