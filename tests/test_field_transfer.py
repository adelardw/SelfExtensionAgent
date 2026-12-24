from types import SimpleNamespace

from src.harness.swarm_evidence import digest, handoff, lessons, references


def test_partial_is_advice_bound_to_failed_content():
    failed = {"unit", "probe:parse:example", "probe:roundtrip"}
    rows = {
        "original": ({"lint"}, failed),
        "regression": (failed, {"lint"}),
        "invented": ({"lint", "new"}, {"unit"}),
        "incomplete": ({"lint", "probe:parse:example"}, {"unit"}),
    }
    owners = {key: key for key in (*rows, "better")}
    assert handoff("x.py", "original", rows, owners) is None
    rows["better"] = ({"lint", "probe:parse:example"}, {"unit", "probe:roundtrip"})
    tip = handoff("x.py", "original", rows, owners)
    ws = SimpleNamespace(
        last_check_revision=2,
        revision=2,
        changed={"x.py"},
        file_digest=lambda _: digest("original"),
    )

    def packet(version=0, failed_check="unit"):
        return tip.packet(ws, {"unit"}, {failed_check}, version)

    assert packet()["gained"] == ("probe:parse:example",)
    assert packet()["actor"] == "better" and packet()["status"] == "unverified_partial"
    assert not packet(1) and not packet(failed_check="other")
    ws.revision = 3
    assert not packet()
    ws.last_check_revision = 3
    ws.file_digest = lambda _: digest("external edit")
    assert not packet()


def test_rank_across_file_without_implementations():
    lean = "\n".join(f"theorem unrelated{i} : True := by trivial" for i in range(610))
    lean += "\n@[simp] theorem tail_exact (x : Nat) :\n  sorted x := by\n  exact private_term"
    info = references(lean, "check sorted tail_exact", lean=True)
    assert "tail_exact" in info and "private_term" not in info and ":=" not in info
    py = "\n".join(f"def helper{i}(x): return x" for i in range(1900))
    py += "\ndef unique_item(a, b=42):\n    return secret_implementation"
    api = references(py, "use unique_item", lean=False, limit=80)
    assert "unique_item(a, b=42)" in api and "secret_implementation" not in api
    assert not references("broken code!", "broken", lean=False)
    assert not references("x" * 512001, "anything", lean=False)
    assert not references("def parse(x):return x", "parse", lean=False, limit=1)


def test_scoped_negative_evidence():
    history = [
        ("main", {"probe:parse:example", "unit", "probe:peer:bad"}),
        ("p1", {"probe:parser:bad"}),
        ("p2", {"probe:parse:bounds"}),
    ]
    assert lessons(history, ["parse"]) == [
        {"actor": "p2", "failed": ["probe:parse:bounds"]},
        {"actor": "main", "failed": ["probe:parse:example"]},
    ]
    assert not lessons(history, ["unrelated"])


def test_named_contract_and_nested_lean_scope():
    text = '''def tokenize(raw):
    """Split an object.

    Parameters
    ----------
    raw : pair of strings
        Both sides are mandatory.

    Returns
    -------
    A list.
    """
'''
    info = references(text, "tokenize", lean=False)
    assert "pair of strings" in info and "A list" not in info
    decls = """namespace Outer
section
theorem alpha : True := by trivial
end
namespace Inner
theorem beta : True := by trivial
end Inner
theorem gamma : True := by trivial
end Outer
theorem delta : True := by trivial"""
    names = references(decls, "alpha beta gamma delta", lean=True)
    assert "Outer.alpha" in names and "Outer.Inner.beta" in names
    assert "Outer.gamma" in names and "theorem delta" in names


def test_native_mandatory_check_runs_real_checker(tmp_path, monkeypatch):
    import json

    from test_swarm_search import Lab, Script, run

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Owner(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            if self.n == 1:
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": "answer.txt", "content": "pass"},
                    }
                )
            assert self.n == 2
            assert "finish" in str(schema.model_json_schema())
            return schema.model_validate({"action": "finish", "summary": "checked"})

    class Checked(Lab):
        async def snapshot_check(self, name, network=False):
            assert name == "unit" and not network
            self.ran = getattr(self, "ran", 0) + 1
            return await super().snapshot_check(name, network)

    model = Owner()
    engine, result = run(
        tmp_path,
        model,
        mode="off",
        backend="openrouter",
        action_protocol="tools",
        lab=Checked,
    )
    assert result["status"] == "done" and model.n == 2 and engine.workspace.ran == 1
    trace = [
        json.loads(line)
        for line in (engine.workspace.directory / "decisions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert trace[1]["origin"] == "mandatory_check"
    assert trace[1]["turn"]["args"] == {"name": "unit"}


def test_large_repair_is_bound_to_named_source_and_current_scope(tmp_path, monkeypatch):
    import asyncio
    import json

    from test_swarm_search import CodingHarness, Script, Workspace

    from src.harness.swarm_evidence import repair_target
    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    for k in range(260):
        (tmp_path / f"a{k}.py").touch()
    target = "zeta.py"
    path = tmp_path / target
    path.write_text('def adjust(x):\n    """A long explanation."""\n    return x-1\n')
    assert not repair_target("Fix ../escape.py")
    assert not repair_target("Fix .hidden/zeta.py")
    assert not repair_target("Fix zeta.py and other.py")
    assert not repair_target("Explain zeta.py")

    class Lab(Workspace):
        async def preview_candidate(self, name, target, source, *, expected):
            assert (
                name == "unit"
                and target == "zeta.py"
                and expected == self.file_digest(target)
            )
            assert "return x-1" in path.read_text()
            self.previews = getattr(self, "previews", 0) + 1
            return {
                "ok": "return x+1" in source,
                "output": "adjust(0) should return one",
            }

        async def snapshot_check(self, name, network=False):
            assert name == "unit" and not network
            self.runs = getattr(self, "runs", 0) + 1
            return {
                "ok": "return x+1" in path.read_text(),
                "output": "adjust(0) should return one",
            }

    class Agent(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            state = json.loads(messages[-1]["content"])
            if self.n <= 2:
                from src.coding.native_tools import compile_tools

                tools = compile_tools(schema)
                assert [t["function"]["name"] for t in tools] == ["edit"]
                spec = tools[0]["function"]["parameters"]
                assert spec.get("required") == ["path", "old", "new"]
                assert spec["properties"]["path"]["enum"] == [target]
                assert "return x-1" in state["inspected_content"][target]
                assert "A long explanation" not in state["inspected_content"][target]
                assert state["failed_checks"] == ["unit"]
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "edit",
                        "args": {
                            "path": target,
                            "old": "return x-1",
                            "new": "return x+1" if self.n == 2 else "return x+2",
                        },
                    }
                )
            assert state["verified"] and self.n == 3
            return schema.model_validate({"action": "finish", "summary": "verified"})

    cfg = {
        "backend": "openrouter",
        "model": "tiny",
        "action_protocol": "tools",
        "reproduce_first": True,
        "adaptive_tools": True,
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "planning": "adaptive",
        "max_turns": 5,
        "orchestration": {"enabled": True, "decision": {"max_calls": 0}},
    }
    model = Agent()
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        engine.run(
            "Fix zeta.py in function adjust. Inspect source, then run check unit to reproduce before editing."
        )
    )
    assert result["status"] == "done" and model.n == 3 and engine.workspace.runs == 2
    assert engine.workspace.previews == 2 and engine.workspace.revision == 1


def test_scoped_edit_rejects_batch_and_stale_or_unseen_span(tmp_path):
    import pytest

    from src.coding.harness import Turn
    from src.coding.orchestration import scoped_schema
    from src.harness.swarm_evidence import edit_schema, exact_candidate

    body = "def calc(n):\n    return n+1\n"
    target = tmp_path / "calc.py"
    target.write_text("# private\n" + body)
    ws = SimpleNamespace(
        root=tmp_path,
        path=lambda _: target,
        file_digest=lambda _: digest(target.read_text()),
    )
    h = ws.file_digest("calc.py")
    span = {"path": "calc.py", "old": "n+1", "new": "n-1"}
    schema = edit_schema(
        scoped_schema(Turn, {"edit"}, False, False, {"finish"}), "calc.py"
    )
    for args in (
        {"changes": [span]},
        dict(span, path="other.py"),
        dict(span, new="n+1"),
        dict(span, new=1),
    ):
        with pytest.raises(ValueError):
            schema.model_validate({"action": "tool", "tool": "edit", "args": args})
    fragment = "FILE calc.py\n" + body
    with pytest.raises(ValueError):
        exact_candidate(ws, "calc.py", h, dict(span, old="private"), fragment)
    target.write_text("changed")
    with pytest.raises(ValueError):
        exact_candidate(ws, "calc.py", h, span, fragment)
