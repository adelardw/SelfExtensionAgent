import asyncio
import json
import sys

import pytest
from test_independent_references import Writer

from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.harness.probes import compile_laws
from src.harness.refutation import challenges
from src.runtime import hitl

TASK = """Create solution.py. Count distinct values in a list of integers.
def count(x):
Public tests:
assert count([1,2]) == 2"""
WRONG = "def count(x):return len(x[:]) # PRIVATE_MARKER"
FIXED = "def count(x):return len(set(x))"
PANEL = "[[[[9,9]],1],[[[2,2,2]],1]]"


@pytest.mark.parametrize(
    "bad",
    [
        "[[[[]],1],[[[]],2]]",
        "[[[[1,2]],0]]",
        "[[[[1,2]],2]]",
        "[[[[1]],true]]",
        "[[[[1]],1.0]]",
        "[[[1],1]]",
        "[[[{}],1]]",
        "[[[[10001]],1]]",
        "[[[[1]],NaN]]",
        '[[[[1]],1,"extra"]]',
        'open("test")',
        "[" * 2049,
        "[[[[1]],1]] trailing",
    ],
)
def test_bad_proposals_are_inert(bad):
    assert not challenges(bad, compile_laws(TASK))


def test_deduplicate_by_input():
    result = challenges("[[[[4,4]],1],[[[4,4]],1],[[[1,2]],2]]", compile_laws(TASK))
    assert len(result) == 1 and result[0].inputs[0] == [[[4, 4]], 1]


class Pair(Writer):
    def __init__(self, examples, contender):
        super().__init__(WRONG, examples, contender)
        self.contender = contender

    async def __call__(self, messages, schema, effort):
        if (
            _active.get() != "main"
            and "Independently implement" in messages[0]["content"]
        ):
            self.answer = self.contender
        return await super().__call__(messages, schema, effort)


def trial(tmp_path, monkeypatch, model, **options):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    cfg = {
        "model": "tiny",
        "bounded_build": True,
        "checks": {
            "public": [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys;sys.path.insert(0,'.');from solution import count;assert count([1,2])==2",
            ]
        },
        "required_checks": ["public"],
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "swarm_refute": True,
        "swarm_literal_examples": False,
        "swarm_crosscheck": True,
        "swarm_compact": True,
        "max_turns": 6,
        "max_total_tokens": 64000,
        "planning": "adaptive",
        "max_delegates": 2,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_depth": 3,
            "max_nodes": 8,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
        **options,
    }
    return asyncio.run(CodingHarness(tmp_path, model=model, config=cfg).run(TASK))


def test_blind_challenge_and_contender(tmp_path, monkeypatch):
    model = Pair(PANEL, FIXED)
    result = trial(tmp_path, monkeypatch, model)
    log = result["swarm_search"]
    assert any(e["kind"] == "compact-request" for e in log)
    assert len(model.packets) == 2, log
    assert all(set(p) == {"specification", "function"} for p in model.packets)
    assert all(
        x not in json.dumps(model.packets) for x in ("PRIVATE_MARKER", "9,9", "9, 9")
    )
    assert any(
        e["kind"] == "refute-select" and not e["credit"] and e["witnesses"] == 2
        for e in log
    )
    assert (tmp_path / "solution.py").read_text() == FIXED
    assert any(e["kind"] == "crosscheck-abstain" for e in log)
    assert result["status"] == "done"


@pytest.mark.parametrize(
    "opts,examples,candidate,n",
    [
        ({"swarm_refute": False}, PANEL, FIXED, 0),
        ({"swarm_verification": False}, PANEL, FIXED, 0),
        ({"swarm_crosscheck": False}, PANEL, FIXED, 0),
        (
            {
                "orchestration": {
                    "enabled": True,
                    "max_nodes": 2,
                    "decision": {"max_calls": 0},
                    "allocation": {
                        "enabled": True,
                        "max_model_calls": 12,
                        "integration_calls": 4,
                    },
                }
            },
            PANEL,
            FIXED,
            0,
        ),
        ({}, "[[[[8]],1]]", FIXED, 1),
        ({}, "[]", FIXED, 1),
        ({}, PANEL, "def count(x):return 1", 2),
        ({}, PANEL, "def count(x):return len(x)", 2),
    ],
)
def test_retain_without_support(tmp_path, monkeypatch, opts, examples, candidate, n):
    model = Pair(examples, candidate)
    result = trial(tmp_path, monkeypatch, model, **opts)
    assert len(model.packets) == n, result["swarm_search"]
    assert (tmp_path / "solution.py").read_text() == WRONG
    assert not any(e["kind"] == "refute-select" for e in result["swarm_search"])


def test_literal_crosscheck(tmp_path, monkeypatch):
    model = Pair("assert count([9,9]) == 1\nassert count([2,2,2]) == 1", FIXED)
    result = trial(tmp_path, monkeypatch, model, swarm_literal_examples=True)
    assert any(e["kind"] == "refute-select" for e in result["swarm_search"])
    assert (tmp_path / "solution.py").read_text() == FIXED


def test_reject_statements_and_nonliteral_data():
    from src.harness.refutation import literal_pairs

    bad = [
        "assert f([1]) == g()",
        "assert g([1]) == 2",
        "assert f([1]) == 2, 'extra'",
        "assert f([1]) == 1; x=0",
        "assert f([1]) == 1 == 1",
        "assert f(*[1]) == 1",
        "assert f(x=[1]) == 1",
        "assert f([1]) != 1",
        "assert f([1]) == 1.0",
    ]
    for s in bad:
        assert literal_pairs(s, "f") == []
    assert literal_pairs("assert f([1,2],-1) == True", "f") == [[[[1, 2], -1], True]]


@pytest.mark.parametrize(
    "ext,decl",
    [
        ("py", "def target(a):\n    return a+1"),
        ("lean", "theorem target : 1 = 1 := by\n  rfl"),
    ],
)
def test_late_decl(tmp_path, ext, decl):
    from src.coding.harness import Workspace
    from src.harness.swarm_evidence import inspect_repair

    path = "logic." + ext
    p = tmp_path / path
    p.write_text("\n" * 399 + decl + "\n")
    ws = Workspace(tmp_path, tmp_path / ".sea/check", {})

    async def read(opts=True, tools=("tree", "read")):
        return await inspect_repair(
            ws, "Repair target in " + path, path, tools, paginate=opts
        )

    try:
        assert not asyncio.run(read(False))
        assert not asyncio.run(read(tools=("tree",)))
        focus, digest, eid = asyncio.run(read())
        assert "line 400 " in focus and decl in focus and digest == ws.file_digest(path)
        assert (
            json.loads((ws.directory / (str(eid) + ".json")).read_text())["output"]
            == focus
        )
        p.write_text("\n" * 209 + decl + "\n" + decl)
        assert not asyncio.run(read())
        p.write_text("\n" * 1600 + decl)
        assert not asyncio.run(read())
        p.write_text("\n" * 310 + decl)
        original = ws.execute

        async def change(name, args, **kw):
            result = await original(name, args, **kw)
            if args["start"] > 1:
                p.write_text("changed")
            return result

        ws.execute = change
        assert not asyncio.run(read())
    finally:
        ws._scratch.cleanup()


def test_lean_body_uses_the_named_statement():
    from src.harness.body_edit import region

    header = "theorem test (n : Nat) : n=n := by\n"
    body = region(
        "A.lean", "FILE A.lean · test starts at line 502 (excerpt)\n" + header + "  rfl"
    )
    assert body.replacement(" by_tactics")["old"] == header + "  rfl"
    assert body.replacement("  simp")["new"] == header + "  simp"
    for payload in ("sorry", "admit", "by\n  sorryAx", "rfl", ""):
        with pytest.raises(ValueError):
            body.replacement(payload)


def test_body_rejects_ambiguous_or_unscoped_header():
    from src.harness.body_edit import region

    assert region("a.py", "FILE a.py · lines 1–1 of 1 (EOF)\ndef f():return 2") is None
    h = "FILE a.py · f starts at line 1 (excerpt)\n"
    assert region("a.py", h + "def f():return 1") is None
    assert region("a.py", h + "def f():\n    pass\ndef g():\n    pass") is None
    assert (
        region("a.py", h + "def f():\n    # [docstring omitted]\n    return 3").old
        == "    return 3"
    )


def test_repair_body_requires_preview_and_live_check(tmp_path, monkeypatch):
    from test_swarm_search import Script, Workspace

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    path = tmp_path / "calc.py"
    path.write_text("\n" * 301 + "def adjust(x):\n    return x-1\n")

    class Lab(Workspace):
        previews = 0
        runs = 0

        async def preview_candidate(self, name, target, source, *, expected):
            self.previews += 1
            assert expected == self.file_digest(target) and "x-1" in path.read_text()
            return {"ok": "return x+1" in source, "output": "check adjust"}

        async def snapshot_check(self, name, network=False):
            self.runs += 1
            return {"ok": "return x+1" in path.read_text(), "output": "check adjust"}

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            self.n += 1
            if self.n == 1:
                assert (
                    json.loads(messages[-1]["content"])["replace_body"]
                    == "    return x-1"
                )
                return schema(content="return x+1")
            return schema.model_validate({"action": "finish", "summary": "ok"})

    cfg = {
        "backend": "openrouter",
        "model": "tiny",
        "action_protocol": "tools",
        "reproduce_first": True,
        "repair_body": True,
        "adaptive_tools": True,
        "checks": {"public": ["public"]},
        "required_checks": ["public"],
        "planning": "adaptive",
        "max_turns": 6,
        "orchestration": {"enabled": True, "decision": {"max_calls": 0}},
    }
    engine = CodingHarness(tmp_path, model=Model(), config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        engine.run("Fix calc.py in function adjust. Check public then finish.")
    )
    assert result["status"] == "done"
    assert engine.workspace.previews == 1 and engine.workspace.runs == 2
    assert path.read_text().endswith("    return x+1\n")


def test_delegated_body_preserves_original_region():
    import pytest

    from src.harness.body_edit import Region

    proof = Region("p.lean", "theorem t : True := by\n", "  rfl", "  ")
    args = proof.replacement("trivial")
    proof.validate(args)
    for change in (
        {"new": "theorem t : False := by\n  trivial"},
        {"old": "  rfl"},
        {"path": "q.lean"},
    ):
        with pytest.raises(ValueError):
            proof.validate({**args, **change})
    fn = Region("x.py", "def f():\n", "    return 0", "    ")
    with pytest.raises(ValueError):
        fn.validate({**fn.replacement("return 1"), "new": "    return 1\nx=2"})
