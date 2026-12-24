import asyncio
import json
import math
import sys
from types import SimpleNamespace as NS

import pytest

from src.coding.budget import budget_for
from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.harness.project_probes import compile_project
from src.harness.reference_math import definitions, reference
from src.harness.references import Case, compare, matches, observe, plan
from src.runtime import hitl


def build(task, files=("solution.py",)):
    return compile_project(task, files, ["public"])


@pytest.mark.parametrize(
    "expr",
    [
        "open(x)",
        "x.__class__",
        "eval(x)",
        "[0]*10000000",
        "sqrt(x,1)",
        "norm(x) # data",
        "abs(z)",
        "__import__('os')",
        "x**x",
        "(lambda: 1)()",
    ],
)
def test_reference_never_runs_user_code(expr):
    assert not list(definitions(f"Reference: f(x) ~= {expr} for all real numbers."))


def test_numerical_escalation_and_abstention():
    d = next(definitions("Reference: resid(x) ~= sqrt(1+x*x)-1 for all real numbers."))
    assert reference(d, {"x": 1})[1] == 56
    tiny = reference(d, {"x": 1e-100})
    assert tiny[1] > 56 and math.isclose(tiny[0], 5e-201, abs_tol=0.0)
    assert reference(d, {"x": 1e-100}, levels=(28, 56, 112)) is None
    d = next(definitions("Reference: ratio(x) ~= 1/x for all real numbers."))
    assert reference(d, {"x": 0}) is None
    assert reference(d, {"x": -2})[0] == -0.5
    assert not matches(True, 1, True)


@pytest.mark.parametrize(
    "expr,x,y,expected",
    [
        ("mean(x)", [1.0, 2.0, 3.0], [], 2),
        ("stdev(x)", [1.0, 3.0], [], 1),
        ("rms(x)", [-1.0, 1.0], [], 1),
        ("dot(x,y)", [1.0, 2.0], [3.0, -4.0], -5),
        ("lis(x)", [1, 2, 2, 3], [], 3),
        ("inversions(x)", [2, 1, 1], [], 2),
        ("variance(x)", [2.0**40, 2.0**40 + 1], [], 0.25),
        ("exp(ln(x))", 2, 0, 2),
    ],
)
def test_closed_form_definitions(expr, x, y, expected):
    d = next(definitions(f"Reference: calc(x,y) ~= {expr} for all real vectors."))
    assert reference(d, {"x": x, "y": y})[0] == expected


def test_independent_multi_file_oracle_exposes_common_error():
    task = """left.rank(x) == right.rank(x) for all integer lists.
left.rank(x) returns the number of inversions for all integer lists."""
    p = build(task, ("left.py", "right.py"))
    assert p.references.panel
    events = []
    s = NS(record=lambda k, **kw: events.append((k, kw)))
    sources = {"left.py": "def rank(z):return 0", "right.py": "def rank(ys):return 0"}
    msg = asyncio.run(p.references.check(s, sources, "live", None))
    assert "Shared mismatch" in msg and "Expected" in msg
    assert events[-1][1]["shared"] > 0
    sources["right.py"] = (
        "def rank(x):return sum(u>v for i,u in enumerate(x) for v in x[i+1:])"
    )
    msg = asyncio.run(p.references.check(s, sources, "live", None))
    assert (
        "left.rank" in msg and "right.rank" not in msg and not events[-1][1]["shared"]
    )


def test_project_handles_reference_without_other_laws(monkeypatch):
    p = build(
        "Implement distance(x), the Euclidean norm of a nonempty list of finite floats."
    )
    assert p and not p.laws and p.references.panel
    events = []
    s = NS(o=NS(ws=None), record=lambda k, **kw: events.append((k, kw)))
    bad = (0, 1, {"solution.py": "def distance(x):return sum(v*v for v in x)**.5"})
    good = (0, 2, {"solution.py": "import math\ndef distance(x):return math.hypot(*x)"})
    monkeypatch.setattr(p, "capture", lambda *_: bad)
    assert "Mismatch" in asyncio.run(p.verify(s, "live", receipt=bad))
    assert p.disputed and events[0][1]["escalated"] > 0
    monkeypatch.setattr(p, "capture", lambda *_: good)
    assert "changed" in asyncio.run(p.verify(s, "live", receipt=bad))
    assert asyncio.run(p.verify(s, "live", receipt=good)) == ""
    assert not p.disputed


def test_unsupported_output_and_unstable_values():
    req = [("f", (i,)) for i in [3, 0]]

    def run(src):
        return asyncio.run(observe({"a.py": src}, req, None))

    assert run("n=0\ndef f(x):\n global n\n n+=1\n return n") == [[2, None], [2, None]]
    assert run("def f(x):return float('nan')") == [[1, None], [1, None]]
    assert run("def f(x):return object()") == [[2, None], [2, None]]
    assert run("print('data')\ndef f(x):return x") is None
    assert run("def f(x):return 1/x")[1] == [1, None]


def test_shared_requires_same_known_wrong_value():
    c = [Case(("a", "b"), (1,), 3, False, 56)]
    assert compare(c, [[0, 2], [0, 2]])[1] == 1
    assert compare(c, [[0, 2], [0, 1]])[1] == 0
    assert compare(c, [[1, None], [1, None]])[1] == 0
    assert compare(c, [[2, None], [2, None]]) == ([], 0, 2)
    assert plan("Implement f(x) in a.py.", (), ()) == ([], 0)


class Writer:
    def __init__(self, source, answer, repair):
        self.source = source
        self.answer = answer
        self.repair = repair
        self.packets = []
        self.steps = 0

    def usage(self):
        return {"tokens": 0, "calls": self.steps + len(self.packets)}

    async def __call__(self, messages, schema, effort):
        with budget_for(self).reserve(100) as r:
            r.sent = True
        if _active.get() != "main":
            packet = json.loads(messages[-1]["content"])
            self.packets.append(packet)
            if "probe_inputs" in packet:
                return schema(
                    content=json.dumps([len(set(x)) for (x,) in packet["probe_inputs"]])
                )
            return schema(
                content=self.answer if "specification" in packet else self.repair
            )
        self.steps += 1
        if self.steps == 1:
            return schema.model_validate(
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": "solution.py", "content": self.source},
                }
            )
        if self.steps == 2:
            return schema.model_validate(
                {"action": "tool", "tool": "check", "args": {"name": "public"}}
            )
        return schema.model_validate({"action": "finish", "summary": "checked"})


BAD = "def fast(x):return len(x) # candidate_marker\ndef slow(x):return len(x)"
GOOD = "def fast(x):return len(set(x))\ndef slow(x):return len(set(x))"
ORACLE = "def fast(x):\n seen=[]\n for v in x:\n  if v not in seen:seen.append(v)\n return len(seen)"
TASK = """Create solution.py. Implement fast and slow returning how many distinct values occur.
fast(x) == slow(x) for all integer lists.
Public tests:
assert fast([1,2])==slow([1,2])==2"""


def trial(tmp_path, monkeypatch, model, task=TASK, enabled=True, calls=12):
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
                "import sys;sys.path.insert(0,'.');from solution import fast,slow;assert fast([1,2])==slow([1,2])==2",
            ]
        },
        "required_checks": ["public"],
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "swarm_information": True,
        "swarm_references": enabled,
        "max_turns": 5,
        "planning": "adaptive",
        "max_delegates": 2,
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "max_nodes": 8,
            "max_depth": 3,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": calls,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
    }
    agent = CodingHarness(tmp_path, model=model, config=cfg)
    return asyncio.run(agent.run(task))


def test_isolated_blind_worker_repair_and_recheck(tmp_path, monkeypatch):
    model = Writer(BAD, ORACLE, GOOD)
    r = trial(tmp_path, monkeypatch, model)
    log = r["swarm_search"]
    blind = [
        p for p in model.packets if "specification" in p and "probe_inputs" not in p
    ]
    assert (
        len(blind) == 1
        and "candidate_marker" not in str(blind)
        and "assert " not in str(blind)
    ), str(log)[:800]
    assert any(e["kind"] == "reference-corroboration" and e["supported"] for e in log)
    assert "draft" not in blind[0] and "answer" not in blind[0]
    assert any(e["kind"] == "reference-built" for e in log), str(log)[:1000]
    assert any(e["kind"] == "reference-check" and e["shared"] for e in log)
    assert any(
        e["kind"] == "reference-check" and e["actor"] == "live" and not e["failed"]
        for e in log
    )
    assert r["status"] == "done"
    assert "set(" in (tmp_path / "solution.py").read_text()


@pytest.mark.parametrize(
    "answer,why",
    [
        ("def fast(x):return 0", "control-or-stability"),
        ("def fast(y):return len(y)", "same-structure"),
    ],
)
def test_bad_reference_cannot_veto(tmp_path, monkeypatch, answer, why):
    r = trial(tmp_path, monkeypatch, Writer(BAD, answer, GOOD))
    assert any(
        e["kind"] == "reference-reject" and e["reason"] == why
        for e in r["swarm_search"]
    )
    assert not any(e["kind"] == "reference-check" for e in r["swarm_search"])
    assert (tmp_path / "solution.py").read_text() == BAD


def test_trusted_reference_requires_no_extra_llm(tmp_path, monkeypatch):
    model = Writer(BAD, ORACLE, GOOD)
    r = trial(
        tmp_path,
        monkeypatch,
        model,
        TASK
        + "\nfast(x) returns the number of distinct elements for all integer lists.",
    )
    assert not any("specification" in p for p in model.packets)
    assert any(
        e["kind"] == "reference-check" and e["shared"] for e in r["swarm_search"]
    )
    assert r["status"] == "done" and "set(" in (tmp_path / "solution.py").read_text()


@pytest.mark.parametrize("enabled,calls", [(False, 12), (True, 4)])
def test_reserve_and_opt_out(tmp_path, monkeypatch, enabled, calls):
    model = Writer(GOOD, ORACLE, GOOD)
    r = trial(tmp_path, monkeypatch, model, enabled=enabled, calls=calls)
    assert not model.packets and r["status"] == "done"


def test_unconverged_definition_does_not_authorize_credit():
    p = build("Reference: scalar(x) ~= 1/(x-x) for all real numbers.")
    assert p.references.skipped and not p.references.panel
    s = NS(record=lambda *_a, **_k: None)
    assert asyncio.run(p.references.check(s, {}, "live", None)) == ""
    assert p.references.disputed


def test_composed_reference_on_two_lists():
    spec = next(
        definitions(
            "Reference: pooled(x,y) ~= (count(x+y), mean(x+y), variance(x+y)) for all nonempty real vectors."
        )
    )
    assert reference(spec, {"x": [1.0, 2.0], "y": [3.0, 4.0]})[0] == [4, 2.5, 1.25]


def test_uncorroborated_same_model_does_not_veto_live(tmp_path, monkeypatch):
    # Both implementations are correct. Blind answer passes the tiny public
    # fixture but is wrong when duplicates occur.
    model = Writer(GOOD, "def fast(x):return len(x)", BAD)
    r = trial(tmp_path, monkeypatch, model)
    log = r["swarm_search"]
    assert any(
        e["kind"] == "reference-check" and e["actor"] == "live" and e["shared"] > 0
        for e in log
    ), str(log)[:450]
    assert (
        "public" in r["checks_passed"]
        and (tmp_path / "solution.py").read_text() == GOOD
    )
    assert any("disagreement" in w for w in r.get("warnings", [])), list(r)


def test_ref_scope_and_static_filter():
    assert not build("Reference: fake(x) ~= sqrt(x) for all real numbers.") is None
    assert not compile_project(
        "Reference: fake(x) ~= sqrt(x) for all real numbers.",
        ["solution.py"],
        ["public"],
        independent=False,
    )
    assert not build(
        "Implement intentionally inconsistent code. Do not compute norm(x)."
    )
    assert not build("Reference: f(x) ~= x.__class__ for all integers.")
    p = build("f(x) == g(x) for all integer lists.")
    assert p and not p.references


def test_literal_precision_repeated_zeros_and_extreme_outputs():
    d = next(definitions("Reference: f(x) ~= (1+1e-100)-1 for all integers."))
    assert reference(d, {"x": 3})[0] == 1e-100
    assert not list(definitions("Reference: f(x) ~= 1e-500+x for all integers."))
    assert not matches(2**1024 - 1, 0, True)


def test_approximate_law_does_not_transfer_stricter_promise():
    p = build(
        "a(x) ~= b(x) for all integers.\nReference: a(x) == x+1 for all integers."
    )
    assert all(c.names == ("a",) for c in p.references.panel)


def test_joint_panel_cancellation_and_scalar_product():
    task = """Reference: add(x,y) ~= sum(x+y) for all nonempty real vectors.
Reference: ip(x,y) ~= dot(x,y) for all nonempty real vectors."""
    panel, _ = plan(task, (), ())
    assert len(panel) <= 32
    assert {c.names[0] for c in panel if c.expected == 1} == {"add", "ip"}
    naive = """def add(x,y): return sum(x)+sum(y)
def ip(x,y):
 total=0.0
 for a,b in zip(x,y):total+=a*b
 return total"""
    rows = asyncio.run(
        observe({"numeric.py": naive}, [(c.names[0], c.args) for c in panel], None)
    )
    wrong, shared, unknown = compare(panel, rows)
    assert not shared and not unknown
    assert {f[3][0] for f in wrong} == {"add", "ip"}


def test_child_can_trigger_first_reference_without_retrying_live(tmp_path, monkeypatch):
    # The first draft never passes the public check.
    model = Writer("def fast(x):return 0\ndef slow(x):return 0", ORACLE, GOOD)
    r = trial(tmp_path, monkeypatch, model)
    log = r["swarm_search"]
    assert sum(e["kind"] == "reference-built" for e in log) == 1, str(log)[:450]
    assert any(e["kind"] == "reference-check" and e["actor"] == "live" for e in log)
