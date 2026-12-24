import asyncio

import pytest
from test_swarm_search import CodingHarness, Script, Workspace

from src.coding.workflows import automatic_swarm
from src.harness.body_edit import Region
from src.harness.compact_edit import Changes, body_only
from src.harness.swarm_evidence import inspect_repair
from src.runtime import hitl


def patch(*edits):
    return Changes(
        edits=[{"start": i, "end": j, "lines": lines} for i, j, lines in edits]
    )


def test_relative_indices_preserve_original():
    region = Region(
        "f.py",
        "def f(a):\n",
        "    a -= 1\n    if a:\n        return 2\n    return 3",
        "    ",
    )
    args = patch((1, 1, ["a += 1", "a *= 2"]), (3, 3, ["    return 1"])).apply(region)
    region.validate(args)
    assert (
        args["new"]
        == "    a += 1\n    a *= 2\n    if a:\n        return 1\n    return 3"
    )
    for edits in [
        [(3, 3, ["x"]), (2, 2, ["x"])],
        [(1, 3, []), (3, 4, [])],
        [(4, 5, [])],
        [(1, 1, ["x\ny"])],
    ]:
        with pytest.raises(ValueError):
            patch(*edits).apply(region)


def test_wrapper_does_not_relax_lean_scope():
    r = Region("F.lean", "theorem proof : True := by\n", "  decide", "  ")
    assert body_only(r, "```lean\nby trivial\n```") == "trivial"
    with pytest.raises(ValueError):
        r.replacement(body_only(r, "by sorry"))
    with pytest.raises(ValueError):
        r.replacement(body_only(r, "here\n```lean\ntrivial\n```"))


def test_paged_docstring_and_late_duplicate(tmp_path):
    p = tmp_path / "a.py"
    source = (
        'def worker(x):\n    """Preserve duplicates."""\n    return x\n'
        + "# note\n" * 1890
    )
    p.write_text(source)
    w = Workspace(tmp_path, tmp_path / ".sea/tmp", {})
    hints = {}

    def read():
        return asyncio.run(
            inspect_repair(
                w,
                "Repair worker in a.py",
                "a.py",
                ["read", "tree"],
                resolve=True,
                paginate=True,
                compact=True,
                hints=hints,
            )
        )

    try:
        assert read() and hints["local_contract"] == "Preserve duplicates."
        p.write_text(source + "def worker(x):\n    return x + 1")
        assert read() is None
    finally:
        w._scratch.cleanup()


def test_defaults_preserve_explicit_modes():
    cfg = {
        "orchestration": {"enabled": True},
        "planning": "adaptive",
        "action_protocol": "tools",
        "required_checks": ["unit"],
    }
    assert automatic_swarm(cfg)["repair_body"]
    for change in (
        {"planning": "required"},
        {"reproduce_first": False},
        {"required_checks": ["a", "b"]},
        {"swarm_compact_edit": False},
    ):
        assert not automatic_swarm({**cfg, **change}).get("repair_body")


@pytest.mark.parametrize("good", [True, False])
def test_local_before_model_and_live_check(tmp_path, monkeypatch, good):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "Logic.lean"
    path.write_text("theorem target : 1 + 1 = 2 := by\n  fail\n")
    calls = []

    class Lab(Workspace):
        verifier_tools = Workspace.verifier_tools - {"probe"}

        async def preview_candidate(self, name, target, source, *, expected):
            assert "fail" in path.read_text()
            calls.append("preview")
            return {"ok": good or "decide" in source, "output": "proof"}

        async def snapshot_check(self, name, network=False):
            calls.append("live")
            return {"ok": "fail" not in path.read_text(), "output": "proof"}

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            calls.append("model")
            if "content" in schema.model_fields:
                return schema(content="by decide")
            return schema.model_validate({"action": "finish", "summary": "ok"})

    cfg = {
        "model": "tiny",
        "backend": "openrouter",
        "action_protocol": "tools",
        "reproduce_first": True,
        "repair_body": True,
        "check_receipt": True,
        "adaptive_tools": True,
        "checks": {"public": ["public"]},
        "required_checks": ["public"],
        "planning": "adaptive",
        "max_turns": 6,
        "swarm_policy": "recursive",
        "swarm_recovery": True,
        "swarm_search": "adaptive",
        "swarm_coevolution": True,
        "swarm_diversity": True,
        "orchestration": {
            "enabled": True,
            "node_harnesses": {"peer": {"modes": ["reason"], "tools": []}},
            "decision": {"max_calls": 0},
            "max_nodes": 4,
            "allocation": {
                "enabled": True,
                "max_model_calls": 8,
                "integration_calls": 5,
            },
        },
    }
    engine = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    out = asyncio.run(
        engine.run("Fix Logic.lean in theorem target. Run check public then finish.")
    )
    assert out["status"] == "done", (
        calls,
        out.get("stop"),
        out["swarm_search"][:4],
        out.get("answer"),
    )
    assert calls[0] == "live" and calls.count("live") == 2
    if good:
        assert calls[:4] == ["live", "preview", "preview", "live"]
    else:
        assert calls.index("model") == 4


def test_explicit_target_avoids_incidental_mentions():
    from src.harness.swarm_evidence import focus_body

    module = "FILE util.py (EOF)\ndef select(x):\n    return x\ndef empty(x):\n    return False"

    def focus(goal):
        return focus_body(module, goal, "util.py", resolve=True, compact=True)

    assert "def select" in focus("Fix select to handle an empty iterable.")
    assert not focus("Fix select to call empty().")
    assert not focus("Repair select and empty.")
    assert not focus("Fix select to avoid an empty iterable. Fix empty too.")
    assert not focus("Fix select to use the empty() result.")
    assert not focus("Repair select for the empty iterator and update empty.")


def test_unfold_single_application_only():
    from src.harness.failure_feedback import unfold_name

    goal = "theorem check : mapF x = foldF y := by"
    a = "def mapF (x : Nat) := x"
    assert unfold_name(a, goal) == "mapF"
    assert unfold_name(a + "\ndef foldF (x : Nat) := x", goal) is None
    assert unfold_name("def mapF]; exact x := 0", goal) is None
    assert unfold_name(a, "theorem mapF : True := by") is None


def test_axis_witness_requires_independent_indices_and_reset():
    from src.harness.compact_edit import loop_invariants

    body = """for row in rows:
    best = None
    for col in columns:
        if a[row] < b[col]:
            best = row
"""
    assert loop_invariants(body) == [
        {"line": 5, "state": "best", "stored_outer": "row", "varying_inner": "col"}
    ]
    for safe in [
        body.replace("best = row", "best = col"),
        body.replace("a[row]", "a[col]"),
        body.replace("best = None", "other = None"),
    ]:
        assert not loop_invariants(safe)


def test_patch_requires_opt_in_and_does_not_repeat_invalid_schema():
    from src.harness.compact_edit import edit_format

    r = Region("f.py", "def measure():\n", "    pass\n" * 11, "    ")
    assert [edit_format(r, n, False) for n in range(3)] == ["body", "lines", "body"]
    assert [edit_format(r, n, False, patch_enabled=True) for n in range(3)] == [
        "patch",
        "body",
        "lines",
    ]
    assert edit_format(r, 0, True, patch_enabled=True) == "body"


def test_compiler_split_is_scoped_and_preserves_first_choice():
    from types import SimpleNamespace

    from src.harness.failure_feedback import Feedback, split_binder

    header = "theorem base {x : Nat} {xs : List α} : [] = xs ↔ xs = [] := by\n"
    assert split_binder(header) == "cases xs <;> simp_all <;> grind"
    assert split_binder("theorem a {foo : Nat} : foobar = 2 := by") is None
    assert split_binder("theorem a {x; skip : Nat} : x = 1 := by") is None
    assert split_binder("theorem a (v : β) : v = v := by") is None
    r = Region("Logic.lean", header, "  fail", "  ")
    state = SimpleNamespace(
        old=header + r.old, before=header + r.old, joint=SimpleNamespace(compact=False)
    )
    baseline = list(Feedback(state, r).tactics())
    state.joint.compact = True
    proposals = list(Feedback(state, r).tactics())
    assert proposals[:1] + proposals[2:] == baseline
    assert proposals[1][1] == "split-binder"
