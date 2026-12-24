import asyncio
import sys

from src.harness.contracts import Allocation, Evidence, compatibility, discover
from src.harness.probes import compile_laws, countermodel, probe
from src.harness.recursive import Candidate

LAW = "unpack(pack(x)) == x for all lists of strings."
ROOT = "def pack(xs): return ','.join(xs)\ndef unpack(s): return s.split(',')"


def test_closed_language():
    assert not compile_laws(
        "assert f(__import__('x')) == 3\nassert f(x) == g(x)\nassert f(1) == 1; quit()\nnot "
        + LAW
    )
    assert not compile_laws("assert f((1,2)) == [1,2]")
    assert len(compile_laws("\n".join(f"assert f({i}) == 1" for i in range(500)))) == 6
    assert len(compile_laws(LAW + "\n" + LAW)) == 1
    assert not compile_laws(r'assert f("\ud800") == 0')


def test_natural_counterexample():
    assert countermodel(
        "theorem t (a b : Nat) : a - b ≤ a ∧ a + b = a := by"
    ).startswith("part2")
    assert countermodel("theorem t (a : Nat) : a < a + 1 := by") is None
    assert countermodel("theorem t (a : Nat) (h : a = 0) : a = 0 := by") is None
    assert countermodel("theorem t (a : Nat) : a * a = 0 := by")
    assert countermodel("theorem t (a : Nat) : a ^ 2 = 0 := by") is None


def test_real_probe():
    laws = compile_laws(LAW + "\nassert pack([]) == ''")
    r = asyncio.run(probe(ROOT, laws))
    assert r.failed == {laws[0].label} and r.passed == {laws[1].label}
    assert r.witnesses[0].endswith("input=[]")
    assert not asyncio.run(
        probe("def pack(x):return x\ndef unpack(x):return x", laws[:1])
    ).failed
    assert asyncio.run(probe("print('untrusted')\n" + ROOT, laws)) is None
    assert asyncio.run(probe("broken code", laws)) is None


def test_compatible_receipt():
    a = Evidence(Candidate("a", "before", False), frozenset(["x", "z"]))
    b = Evidence(
        Candidate("b", "after", False), frozenset(["x", "y"]), frozenset(["z"])
    )
    assert compatibility(a, b) == {
        "kept": ["x"],
        "lost": ["z"],
        "gained": ["y"],
        "unresolved": ["z"],
    }


def test_regression_memory():
    calls = []

    async def dispatch(parent, jobs):
        calls.append(jobs[0])
        return [(str(len(calls)), f"def unpack(s): return [{len(calls)}]")]

    async def check(actor, s):
        return Evidence(
            Candidate(actor, s, False), frozenset(["unpack"]), frozenset(["pack"])
        )

    initial = Evidence(
        Candidate("main", ROOT, False), frozenset(["pack"]), frozenset(["unpack"])
    )
    policy = Allocation(3, 3, 3)
    assert (
        asyncio.run(
            policy.solve(initial, discover(ROOT, "")[1], dispatch, check, lambda _: 3)
        )
        is None
    )
    assert calls[1].context["possible_issues"]["previous_regression"] == ["pack"]
    assert calls[-1].context["draft"] == ROOT


def test_real_application(tmp_path, monkeypatch):
    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    cfg = {
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy; m=runpy.run_path('answer.py'); assert m['unpack'](m['pack'](['a']))==['a']",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "orchestration": {
            "enabled": True,
            "local_slots": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 4,
            },
        },
    }
    model = Model(
        original=ROOT, proposals=("def pack(xs):return xs", "def unpack(s):return s")
    )
    result = asyncio.run(
        CodingHarness(tmp_path, model=model, config=cfg).run(
            "Create answer.py implementing pack and unpack. Check unit.\n" + LAW
        )
    )
    assert result["status"] == "done"
    trace = result["swarm_search"]
    assert any(e["kind"] == "probe" and e["failed"] for e in trace)
    assert any(e["kind"] == "contract-compatibility" and e["gained"] for e in trace)
    assert "split" not in (tmp_path / "answer.py").read_text()


def test_numerical_warning_does_not_hide_counterexample():
    laws = compile_laws("transform(X, Z) is batch invariant.")
    result = asyncio.run(
        probe("import numpy as np\ndef transform(X,Z):return X, Z/0", laws)
    )
    assert result and result.failed


def test_stalled_wave_resets_context():
    policy = Allocation(3, 3, 3)
    calls = []

    async def dispatch(parent, jobs):
        calls.extend(jobs)
        return [(str(len(calls)), "def unpack(s): return s.split(',')")]

    async def check(actor, s):
        return Evidence(
            Candidate(actor, s, False, "wrong"),
            frozenset(["pack"]),
            frozenset(["unpack"]),
        )

    initial = asyncio.run(check("main", ROOT))
    asyncio.run(
        policy.solve(initial, discover(ROOT, "")[1], dispatch, check, lambda _: 3)
    )
    assert "draft" not in calls[-1].context and calls[-1].role == "reason"
    assert calls[-1].context["failure"] == "wrong"


def test_rewrite_fragment():
    from src.harness.contracts import alternate_proof

    assert not alternate_proof("bad", "")
    goal = "theorem t (x : Nat) : x = x ∧ x ≤ x + 1 := by"
    text = alternate_proof(goal, "theorem x; unsafe\ndef a : Nat := 1")
    assert "unsafe" not in text and "omega" in text


def test_paired_input():
    from src.harness.contracts import paired_input

    laws = compile_laws("prep(X, Z) is batch invariant.")
    src = (
        "def prep(a,b):return a,b\ndef f(x):\n    a,_=prep(x.copy(),None)\n    return a"
    )
    assert paired_input(src, ()) is None
    assert paired_input(src.replace("a,_", "a,b"), laws) is None
    assert paired_input(src, laws).count("x.copy()") == 1
    assert paired_input(src.replace("x.copy()", "x"), laws).count("prep(x, x)") == 1


def test_adapter_uses_external_verifier():
    source = "def prep(a,b): return a,b\ndef f(x):return None"
    seen = []

    async def dispatch(parent, jobs):
        return [("x", "def f(x):\n    a,_=prep(x,None)\n    return a")]

    async def check(actor, s):
        seen.append(s)
        return Evidence(Candidate(actor, s, "prep(x, x)" in s))

    r = asyncio.run(
        Allocation(2, 2, 2).solve(
            Evidence(Candidate("main", source, False), failed=frozenset(["f"])),
            discover(source, "")[1],
            dispatch,
            check,
            lambda _: 2,
            task="prep(X, Z) is batch invariant.",
        )
    )
    assert r and r.source == seen[-1] and len(seen) == 2
