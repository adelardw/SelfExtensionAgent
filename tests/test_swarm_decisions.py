import asyncio

import pytest

from src.harness.marginal import Marginal
from src.harness.probes import compile_laws, probe


def test_repeated_observations_only_count_after_completed_waves():
    m = Marginal()
    evidence = {"start": ({"one"}, {"two"})}
    errors = [("main", "bad", "same")]
    assert m.observe(evidence, errors, 0, 6, 18000)["limit"] == 6
    assert m.observe(evidence, errors, 0, 6, 18000) is None
    m.dispatched += 2
    assert m.observe(evidence, errors, 5000, 4, 13000)["action"] == "narrow"
    m.dispatched += 1
    assert m.observe(evidence, errors, 7500, 3, 10500)["action"] == "return"
    assert m.cap == 0


def test_gains_restore_delegation_within_reserve():
    m = Marginal()
    m.observe({}, [], 0, 5, 17000)
    m.dispatched = 2
    m.observe({}, [], 4000, 3, 13000)
    m.dispatched = 3
    decision = m.observe({"p": ({"api"}, {"test"})}, [], 8000, 2, 9000)
    assert decision["stalls"] == 0 and decision["gain"] == 1 and decision["limit"] == 2
    m.dispatched = 5
    assert m.observe({}, [], 16000, 1, 1000)["action"] == "reserve"


def test_relations_no_eval_and_exact_small_witness():
    laws = compile_laws(
        "sorted(f(x)) == sorted(x) for all lists of integers.\nf(f(x)) == f(x) for all lists of integers."
    )
    assert len(laws) == 2
    assert not compile_laws(
        "len(f(x)) == len(x) for all lists of integers except empty\nfoo.__call__(x) == f(x) for all lists of strings"
    )
    bad = asyncio.run(probe("def f(x): return sorted(set(x))", laws))
    assert bad.failed == {laws[0].label} and bad.witnesses[0].endswith("input=[0, 0]")
    assert not asyncio.run(probe("def f(x): return sorted(x)", laws)).failed


def test_relations_cover_strings_and_composition():
    laws = compile_laws("""len(f(x)) == len(x) for all lists of strings.
f(x) == g(x) for all lists of strings.
f(x + y) == f(x) + f(y) for all lists of strings.
s(x) == s(x[::-1]) for all lists of strings.
s(x) == sorted(s(x)) for all lists of strings.""")
    assert len(laws) == 5
    good = "def f(x): return list(x)\ndef g(x): return x.copy()\ndef s(x): return sorted(x)"
    assert not asyncio.run(probe(good, laws)).failed
    assert asyncio.run(probe(good.replace("list(x)", "sorted(x)"), laws)).failed == {
        laws[1].label,
        laws[2].label,
    }


@pytest.mark.parametrize(
    "behavior", ["valid", "rechecked", "stale", "missing", "failed", "steered"]
)
def test_delivery_needs_fresh_evidence(tmp_path, monkeypatch, behavior):
    from test_swarm_search import Lab, Script, run

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class TestLab(Lab):
        async def snapshot_check(self, name, network=False):
            if behavior in {"stale", "rechecked"}:
                path = self.root / "dependency"
                path.write_text(
                    "new"
                    if behavior == "rechecked" or not path.exists()
                    else path.read_text() + "!"
                )
            if behavior == "steered":
                self.orchestrator.control.post("Wait for review", interrupt=False)
            return {"ok": behavior != "failed", "output": "evidence"}

    class Writer(Script):
        async def __call__(self, messages, schema, effort):
            if self.n:
                raise ValueError("model unavailable")
            return await super().__call__(messages, schema, effort)

    model = Writer(original="pass")
    _, result = run(
        tmp_path,
        model,
        mode="off",
        lab=TestLab,
        check_receipt=behavior != "missing",
        backend="openrouter",
        action_protocol="tools",
        adaptive_tools=True,
        learn=False,
    )
    assert result["completion"]["check_receipt"] == (behavior in {"valid", "rechecked"})
    if behavior == "stale":
        assert not result["checks_passed"]
    if behavior == "rechecked":
        assert result["tools_used"].count("check") == 2
    if behavior in {"valid", "rechecked"}:
        assert model.n == 1 and result["status"] == "done"
        assert (
            result["checks_passed"] == ["unit"]
            and "answer.txt" in result["final_answer"]
        )
    else:
        assert result["status"] != "done"


def test_owner_handles_syntax_only_failure():
    from src.harness.marginal import Marginal

    policy = Marginal()
    decision = policy.observe(
        {}, [("main", "bad", "SyntaxError: invalid syntax")], 50, 5, 20000
    )
    assert (decision["limit"], decision["action"]) == (0, "owner")


def test_multiline_and_qualified_source_boundaries():
    from src.harness.swarm_evidence import focus_body

    fragment = """FILE defs.py · 1–9 (EOF)
def read_raw(
    source,
):
    return source

def read_parsed(x):
    return 7
"""
    code = focus_body(fragment, "Fix read_raw in defs.py", "defs.py")
    assert "return source" in code and "read_parsed" not in code
    assert focus_body(fragment, "Fix PARSED input", "defs.py") == fragment
    assert focus_body(fragment, "Fix read in defs.py", "defs.py") == fragment
    assert focus_body(fragment, "Fix read_raw and read_parsed", "defs.py") is None
    assert focus_body(fragment.replace("(EOF)", ""), "Fix raw", "defs.py") is None
    lean = """FILE Logic.lean · 1–4 (EOF)
theorem _root_.Theory.identity_map (a : Nat) : a = a := by
  rfl
lemma other : True := by trivial
"""
    code = focus_body(lean, "Fix Theory.identity_map", "Logic.lean")
    assert "rfl" in code and "other" not in code


def test_project_probe_supports_vector_and_pair_returns():
    def dependencies(root):
        (root / "runtime").mkdir()
        (root / "runtime" / "helper.py").write_text(
            "def center(X):return X.mean(axis=0)"
        )

    laws = compile_laws("project(X, Z) is batch invariant.")
    src = "from helper import center\ndef project(X,Z):return "
    for expr in ("Z-center(X)", "(X-center(X),Z-center(X))"):
        report = asyncio.run(probe(src + expr, laws, prepare=dependencies))
        assert report and not report.failed
    for expr in ("Z-center(Z)", "(Z,Z)", "Z*float('inf')"):
        report = asyncio.run(probe(src + expr, laws, prepare=dependencies))
        assert report and report.failed
    assert asyncio.run(probe(src + "Z", laws)) is None


@pytest.mark.parametrize("turns,finished", [(1, False), (2, True)])
def test_receipt_at_turn_boundary_never_adds_a_model_or_tool_call(
    tmp_path, monkeypatch, turns, finished
):
    from test_swarm_search import Script, run

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    model = Script(original="pass")
    _, result = run(
        tmp_path,
        model,
        mode="off",
        check_receipt=True,
        max_turns=turns,
        backend="openrouter",
        action_protocol="tools",
        adaptive_tools=True,
        learn=False,
    )
    assert model.n == 1 and result["tools_used"] == ["write", "check"][:turns]
    assert result["completion"]["check_receipt"] == finished
    assert (result["status"] == "done") == finished


def test_batch_property_does_not_invent_a_return_signature():
    from src.harness.obligations import feedback, matrix_hint

    laws = compile_laws(
        "project(X, Z) is batch invariant.\npredict(X, y, Z) is batch invariant."
    )
    assert "declared return shape" in feedback(laws[0], None)
    assert "declared output" in matrix_hint(laws)
