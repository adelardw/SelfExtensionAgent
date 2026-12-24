import asyncio

import pytest

from src.coding.native_tools import MissingFinalCall, decode_call
from src.harness.body_edit import Region
from src.harness.range_guard import widen_product
from src.runtime import hitl

REGION = Region("score.py", "def score(x, y):\n", "    return 0", "    ")
MODULE = "import numpy as lib\n" + REGION.prefix + REGION.old
COUNTS = "    a = lib.int64(x)\n    b = lib.int64(y)\n"
ROOT = "    return lib.sqrt(a * b)"


@pytest.mark.parametrize("op", ["log", "sqrt", "log10", "log1p", "log2", "cbrt"])
def test_widen_before_multiplication(op):
    expr = ROOT.replace("sqrt", op)
    assert widen_product(MODULE, REGION, COUNTS + expr) == COUNTS + expr.replace(
        "a * b", "lib.float64(a) * b"
    )


@pytest.mark.parametrize(
    "body",
    [
        COUNTS + "    return a * b",
        COUNTS + "    return lib.sqrt(lib.float64(a) * b)",
        COUNTS + "    return lib.sqrt(a[0] * b)",
        COUNTS + "    return lib.sqrt(a * b, out=x)",
        COUNTS + "    lib = x\n" + ROOT,
        COUNTS + "    a = x\n" + ROOT,
        COUNTS + "    return lib.log(a * b) + lib.sqrt(b * a)",
        COUNTS.replace("int64", "float64") + ROOT,
        COUNTS + "    return lib.sqrt(a * b",
    ],
)
def test_abstain(body):
    assert widen_product(MODULE, REGION, body) is None


def test_shadow_and_repeated_import():
    for extra in ("lib = 3\n", "import numpy as other\n"):
        assert not widen_product(extra + MODULE, REGION, COUNTS + ROOT)


@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "off",
        "changed",
        "steer",
        "incomplete",
        "disputed",
        "bad-preview",
        "normal",
        "last",
        "timeout",
        "bad-live",
        "unknown",
        "new-file",
        "scope-error",
        "unrelated-error",
        "detected-only",
    ],
)
def test_checked_finish(tmp_path, monkeypatch, case):
    from test_swarm_search import CodingHarness, Script, Workspace

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "score.py"
    path.write_text(MODULE + "\n")
    failed = {
        "ok": False,
        "output": "FAILED test_score.py::test_pair - wrong\n1 failed, 1 passed in 0.02s",
    }
    passed = {"ok": True, "output": "2 passed in 0.03s"}

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            if case == "bad-preview":
                return dict(passed, truncated=True)
            return passed

        async def snapshot_check(self, name, network=False):
            if not self.changed:
                return (
                    failed
                    if case != "unknown"
                    else {"ok": False, "output": "exception"}
                )
            if case == "incomplete":
                return dict(passed, output="some tests passed")
            if case == "timeout":
                return dict(passed, timed_out=True)
            if case == "bad-live":
                return dict(passed, truncated=True)
            return passed

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            if self.n == 1:
                return schema(
                    content=COUNTS
                    + (
                        ROOT
                        if case in {"disputed", "detected-only"}
                        else "    return lib.sqrt(a) * lib.sqrt(b)"
                    )
                )
            if case == "changed":
                path.write_text(MODULE + "\n")
            if case == "new-file":
                (tmp_path / "added.py").write_text("print(1)")
            if case == "steer":
                engine.control.post("Stop for review", interrupt=False)
            if case == "normal":
                return schema.model_validate({"action": "finish", "summary": "ok"})
            if case == "unrelated-error":
                raise ValueError("unrelated error")
            if case == "scope-error":
                return decode_call(
                    {0: {"name": "write", "arguments": "{}"}},
                    [{"function": {"name": "finish"}}],
                )
            return decode_call({}, [{"function": {"name": "finish"}}])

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
        "max_turns": 4 if case == "last" else 7,
        "swarm_policy": "recursive",
        "swarm_recovery": True,
        "swarm_search": "adaptive",
        "swarm_checked_finish": case != "off",
        "swarm_range_guard": case == "disputed",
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
        engine.run("Fix score.py in function score. Check public then finish.")
    )
    assert result["completion"]["recovered_finish"] == (case in {"recover", "last"}), (
        model.n,
        result["completion"],
        result["swarm_search"],
    )
    assert (result["status"] == "done") == (case in {"recover", "last", "normal"})
    if case in {"recover", "last"}:
        assert model.n == 2 and result["checks_passed"] == ["public"]
        assert "No positive experience" in str(result["warnings"])
    if case == "disputed":
        assert "lib.float64(a)" in path.read_text()
        assert "withheld" in str(result["warnings"])


def test_missing_call_is_scoped_to_finish():
    with pytest.raises(MissingFinalCall):
        decode_call({}, [{"function": {"name": "finish"}}])
    for names in (["edit"], ["finish", "edit"], []):
        with pytest.raises(ValueError) as err:
            decode_call({}, [{"function": {"name": n}} for n in names])
        assert not isinstance(err.value, MissingFinalCall)


def test_unrelated_integer_does_not_change_floating_product():
    for decl in ("lib.float64", "lib.longdouble"):
        body = (
            f"    n = lib.int64(1)\n    a = lib.sum(x.astype({decl}))\n    b = lib.sum(y.astype({decl}))\n"
            + ROOT
        )
        assert widen_product(MODULE, REGION, body) is None


def test_reductions_and_non_ascii_positions():
    body = """    data = lib.asarray(x, dtype=lib.int32)
    левый = lib.sum(data)
    правый = lib.prod(data)
    return левый / lib.log(левый * правый)"""
    assert widen_product(MODULE, REGION, body) == body.replace(
        "log(левый", "log(lib.float64(левый)"
    )


def test_cli_checked_finish(monkeypatch, tmp_path):
    from omegaconf import OmegaConf

    from src.coding import cli, harness
    from src.config import config_paths

    monkeypatch.setattr(
        config_paths,
        "load_base_config",
        lambda: OmegaConf.create(
            {"coding": {"backend": "openrouter", "adaptive_tools": True}}
        ),
    )
    monkeypatch.setattr(hitl, "set_confirmer", lambda *_: None)
    monkeypatch.setattr(hitl, "set_work_mode", lambda *_: None)
    args = [
        "fix score.py",
        "--root",
        str(tmp_path),
        "--auto",
        "--repair-body",
        "--swarm",
        "recursive",
        "--require-check",
        "public",
        "--swarm-checked-finish",
    ]
    for invalid in (
        [],
        ["--action-protocol", "tools", "--no-swarm-recovery"],
        ["--action-protocol", "tools", "--check-receipt"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(args + invalid)
        assert exc.value.code == 2

    class Stub:
        def __init__(self, root, config):
            assert all(
                config[k]
                for k in (
                    "swarm_checked_finish",
                    "swarm_recovery",
                    "swarm_range_guard",
                    "swarm_repair_ledger",
                    "swarm_failure_feedback",
                )
            )

        async def run(self, *a, **kw):
            return {"status": "done", "final_answer": "ok"}

    monkeypatch.setattr(harness, "CodingHarness", Stub)
    assert cli.main(args + ["--action-protocol", "tools", "--swarm-range-guard"]) == 0
