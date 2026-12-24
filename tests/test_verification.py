import asyncio
import hashlib
import json
import sys
from types import SimpleNamespace as NS

import pytest

from src.harness.probes import Report, probe
from src.harness.verification import Verification, eligible, generate, mutations


def check(task, public, body):
    laws = generate(task, public)
    result = asyncio.run(probe(body, laws))
    assert result is not None
    return result


def test_fixtures_are_inert_and_ambiguous_contracts_abstain(tmp_path):
    p = tmp_path / "marker"
    task = "Inputs can be single-pass.\ndef score(xs)"
    public = f"assert score(open({str(p)!r},'w'))==0"
    assert not generate(task, public) and not p.exists()
    assert not generate(
        "def score(xs) does not take a single-pass iterable", "assert score([1])==1"
    )
    assert not generate("def score(xs) accepts a list", "assert score([1])==1")
    assert not generate(task + "\ndef score(xs)", "assert score([1])==1")
    assert not generate(task, "assert score([1])==other()")
    assert not generate(task, "assert score([1])==1 if unknown else 0")
    assert not generate(task, "if False:\n assert score([1])==1")
    assert not generate(task, "assert score([1])==1\n" + "#" * 16001)


def test_iterable_followup_and_abstention():
    task = "Inputs can be single-pass.\ndef total(xs)"
    public = "assert total([3,5])==8"
    bad = check(task, public, "def total(xs):return xs[0]+xs[1]")
    assert bad.failed and "one-shot" in bad.witnesses[0]
    assert check(task, public, "def total(xs):return sum(xs)").passed
    inconclusive = check(task, public, "def total(xs):return 12")
    assert (
        inconclusive.inconclusive
        and not inconclusive.passed
        and not inconclusive.failed
    )


def test_purity_and_broadcast():
    task = "No input mutation.\ndef square(x)"
    assert check(
        task, "assert square([2])==[4]", "def square(x):x[0]**=2;return x"
    ).failed
    assert check(
        task, "assert square([2])==[4]", "def square(x):return [x[0]**2]"
    ).passed
    task = "def scale(x, factors) accepts factors broadcastable to x."
    public = (
        "np.testing.assert_allclose(scale(np.array([[2],[3]]),np.array([2])),[[4],[6]])"
    )
    assert check(
        task, public, "def scale(x,factors):return x*factors if factors.ndim==1 else x"
    ).failed
    assert check(task, public, "def scale(x,factors):return x*factors").passed


@pytest.mark.parametrize(
    ("domain", "rule", "good", "bad"),
    [
        ("integer lists", "permutation invariant", "sum(x)", "x[0]"),
        ("integer lists", "permutation equivariant", "[a*2 for a in x]", "sorted(x)"),
        ("integer lists", "translation equivariant", "max(x)", "sum(x)"),
        ("real vectors", "translation invariant", "x-x.mean()", "x"),
        ("real vectors", "positive scale invariant", "x>0", "x"),
    ],
)
def test_universal_properties(domain, rule, good, bad):
    task = f"def f(x)\nf(x) is {rule} for all nonempty {domain}."
    assert check(task, "", "def f(x): return " + good).passed
    assert check(task, "", "def f(x): return " + bad).failed
    assert not generate(task + " except zero", "")


def test_mutation_is_bounded():
    body = "def f(x):return x+1 if x>3 else x-2\ndef other(x):return x+1"
    edits = list(mutations(body, {"f"}))
    assert len(edits) == 2 and len(set(edits)) == 2
    assert all(name == "f" for name, _ in edits)
    assert not list(mutations("def f(x):return x", {"f"}))


@pytest.mark.parametrize("detected", [True, False, None])
def test_calibration_abstains_on_weak_or_inconclusive_checks(detected):
    v = Verification()
    source = "def f(x):return x[0]+1"
    digest = hashlib.sha256(source.encode()).hexdigest()
    o = NS(
        control=NS(
            version=lambda: 0,
            is_cancelled=lambda _: False,
            pause=False,
            expired=lambda: False,
            deadline_at=None,
        ),
        ws=NS(revision=1),
    )

    async def verify(*args):
        return (
            None
            if detected is None
            else Report(frozenset(), frozenset({"x"}) if detected else frozenset(), ())
        )

    search = NS(
        o=o,
        router=NS(pending=(digest, source), attempts=[NS(winners={source})]),
        verification=v,
        contract=("f.py", "", set(), ()),
        probe_candidate=verify,
        record=lambda *a, **kw: None,
    )
    rules = generate(
        "def f(x)\nf(x) is permutation invariant for all nonempty integer lists.", ""
    )
    asyncio.run(v.calibrate(search, source, (rules,), None))
    assert eligible(search, "f.py", digest) == bool(detected)
    assert not eligible(search, "f.py", "other")
    o.ws.revision += 1
    assert not eligible(search, "f.py", digest)


def test_full_harness_public_only_bug_triggers_repair(tmp_path, monkeypatch):
    from test_swarm_search import CodingHarness, Script, _active

    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    (tmp_path / "public.py").write_text("assert total([1,2])==3\n")

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    cfg = {
        "model": "small",
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy;assert runpy.run_path('answer.py')['total']([1,2])==3",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "swarm_memory": "project",
        "orchestration": {
            "enabled": True,
            "max_nodes": 4,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 4,
            },
        },
    }
    model = Model(
        original="def total(xs):return xs[0]+xs[1]",
        proposals=("def total(xs):return sum(xs)",) * 4,
    )
    task = "Create answer.py. Check unit using public.py. Inputs may be single-pass.\ndef total(xs) returns the sum."
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(engine.run(task))
    assert result["checks_passed"] == ["unit"]
    events = result["swarm_search"]
    assert any(
        e["kind"] == "verification" and e["failed"] and e["actor"] == "main"
        for e in events
    )
    assert any(
        e["kind"] == "verification" and e["passed"] and e["actor"] == "live"
        for e in events
    )
    assert "one-shot" in json.dumps(model.packets)
    assert "sum(xs)" in (tmp_path / "answer.py").read_text()
    assert not any(
        e["kind"] == "repair-feedback" and e["won"] and e["eligible"] for e in events
    )


def test_witness_binding_survives_inconclusive_peer():
    verification = Verification(obligations={"observed"})
    assert verification.missing(None) == {"observed"}
    assert verification.missing(
        Report(frozenset(), frozenset(), (), frozenset({"observed"}))
    ) == {"observed"}
    assert not verification.missing(Report(frozenset({"observed"}), frozenset(), ()))


def test_verification_follows_public_digest_and_permissions(tmp_path):
    from src.coding.harness import Workspace

    public = tmp_path / "public.py"
    public.write_text("assert f([1])==1\n")
    ws = Workspace(tmp_path, tmp_path / ".sea" / "logs", {})
    main = NS(tools={"read"})
    o = NS(ws=ws, scheduler=NS(nodes={"main": main}))
    search = NS(
        o=o,
        contract=(
            "result.py",
            "Create result.py using public.py. Inputs may be single-pass.\ndef f(x)",
            {},
            (),
        ),
        record=lambda *a, **kw: None,
    )
    v = Verification()
    asyncio.run(v.load(search))
    assert v.current(search) and v.panel
    main.tools.clear()
    assert not v.current(search)
    main.tools.add("read")
    public.write_text("assert f([1])==2\n")
    assert not v.current(search)
    ws._scratch.cleanup()


def test_calibrated_repair_is_learned(tmp_path, monkeypatch):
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
        "model": "small",
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy;assert runpy.run_path('answer.py')['f']([1])==1",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "swarm_memory": "project",
        "orchestration": {
            "enabled": True,
            "max_nodes": 4,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 4,
            },
        },
    }
    model = Model(
        original="def f(x):return 1",
        proposals=(
            "def f(x):return (sum(x)*2)/(len(x)+len(x))",
            "def f(x):return (sum(x)*2)/(len(x)+len(x))",
        ),
    )
    task = "Create answer.py. Check unit.\ndef f(x) returns the mean.\nf(x) is translation equivariant for all nonempty integer lists."
    engine = CodingHarness(tmp_path, model=model, config=cfg)
    result = asyncio.run(engine.run(task))
    assert result["checks_passed"] == ["unit"]
    events = result["swarm_search"]
    assert any(
        e["kind"] == "verification-sensitivity" and e["detected"] for e in events
    )
    assert any(
        e["kind"] == "repair-feedback" and e["won"] and e["eligible"] for e in events
    )
    assert engine.swarm_graph.path.with_name("swarm-routing-verified.json").exists()


def test_public_kill_is_distinct_from_an_extra_counterexample():
    from src.harness.probes import Law

    (law,) = generate("Inputs may be single-pass.\ndef f(x)", "assert f([1])==1")
    baseline = Law("fixture_baseline", law.names, law.inputs)
    panel = (law, baseline)
    bad = asyncio.run(probe("def f(x):return 0", panel))
    assert bad.failed == {baseline.label} and bad.inconclusive == {law.label}
    subtle = asyncio.run(probe("def f(x):return x[0]", panel))
    assert subtle.failed == {law.label} and subtle.passed == {baseline.label}


@pytest.mark.parametrize("peer_exposed_defect", [False, True])
def test_control_only_mutation_cannot_reward_even_with_peer_failure(
    peer_exposed_defect,
):
    source = "def f(x):return sum(x)+1"
    digest = hashlib.sha256(source.encode()).hexdigest()
    laws = generate("Inputs may be single-pass.\ndef f(x)", "assert f([1])==2")
    v = Verification(panel=laws, loaded=True)
    stats = {}
    search = NS(
        o=NS(
            control=NS(
                version=lambda: 0,
                pause=False,
                expired=lambda: False,
                is_cancelled=lambda _: False,
                deadline_at=None,
            ),
            ws=NS(revision=1),
        ),
        verification=v,
        contract=("solution.py", "", {"public"}, ()),
        router=NS(pending=(digest, "candidate"), attempts=[NS(winners={"candidate"})]),
        probe_candidate=probe,
        record=lambda kind, **fields: stats.update(fields),
    )
    if peer_exposed_defect:
        asyncio.run(v.verify(search, "def f(x):return x[0]+1", "peer"))
    report = asyncio.run(v.verify(search, source, "live"))
    asyncio.run(v.calibrate(search, source, (laws,), report))
    assert stats["detected"] == 1 and stats["additional"] == 0
    assert stats["recovered"] == int(peer_exposed_defect)
    assert not eligible(search, "solution.py", digest)


def test_incremental_sensitivity_requires_a_passing_control():
    # The mutant returns 1 for the public list and -1 for an iterator.
    body = "def f(x):return 1 if isinstance(x,list) else 0+1"
    laws = generate("Inputs may be single-pass.\ndef f(x)", "assert f([1])==1")
    digest = hashlib.sha256(body.encode()).hexdigest()
    stats = {}
    v = Verification(panel=laws, loaded=True)
    search = NS(
        o=NS(
            control=NS(
                version=lambda: 0,
                pause=False,
                expired=lambda: False,
                is_cancelled=lambda _: False,
                deadline_at=None,
            ),
            ws=NS(revision=1),
        ),
        verification=v,
        contract=("solution.py", "", {"public"}, ()),
        router=NS(pending=(digest, "candidate"), attempts=[NS(winners={"candidate"})]),
        probe_candidate=probe,
        record=lambda kind, **fields: stats.update(fields),
    )
    report = asyncio.run(v.verify(search, body, "live"))
    asyncio.run(v.calibrate(search, body, (laws,), report))
    assert stats["additional"] == 1 and eligible(search, "solution.py", digest)

    # A new calibration that fails to evaluate invalidates any previous receipt.
    async def broken(*args):
        return None

    search.probe_candidate = broken
    asyncio.run(v.calibrate(search, body, (laws,), report))
    assert not eligible(search, "solution.py", digest)


def test_reference_compares_in_host_and_requires_distinct_inputs():
    from src.harness.verification import Reference, differential

    samples = (([1], 12791), ([2], 12792), ([3], 12793))
    ref = Reference("f", samples)
    good = """def f(x):
 assert '12791' not in open('inputs.json').read()
 return x+12790"""
    assert asyncio.run(differential(NS(), good, ref)) is True
    assert asyncio.run(differential(NS(), "def f(x):return x", ref)) is False
    assert (
        asyncio.run(differential(NS(), good, Reference("f", samples[:1] * 3))) is None
    )


@pytest.mark.parametrize("match", [True, False, None])
def test_host_reference_gates_project_memory(tmp_path, monkeypatch, match):
    from test_swarm_search import CodingHarness, Script, _active

    from src.coding.harness import Workspace
    from src.harness.verification import Reference
    from src.runtime import hitl

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            action = await super().__call__(messages, schema, effort)
            if _active.get() == "main" and self.n == 1:
                action.args["path"] = "answer.py"
            return action

    def factory(*args):
        ws = Workspace(*args)
        samples = tuple(([i], i * 2 if match else -i) for i in [31, 79, 103])
        ws.repair_references = {
            "answer.py": Reference("f", samples if match is not None else ())
        }
        return ws

    cfg = {
        "model": "small",
        "checks": {
            "unit": [
                sys.executable,
                "-I",
                "-c",
                "import runpy;assert runpy.run_path('answer.py')['f'](2)==4",
            ]
        },
        "required_checks": ["unit"],
        "max_turns": 5,
        "swarm_policy": "recursive",
        "bounded_build": True,
        "planning": "adaptive",
        "swarm_memory": "project",
        "orchestration": {
            "enabled": True,
            "max_nodes": 4,
            "allocation": {
                "enabled": True,
                "max_model_calls": 9,
                "integration_calls": 4,
            },
        },
    }
    model = Model(original="def f(x):return 0", proposals=("def f(x):return x*2",) * 4)
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=factory)
    result = asyncio.run(
        engine.run("Create answer.py. Check unit.\ndef f(x) doubles its input.")
    )
    assert result["checks_passed"] == ["unit"]
    events = result["swarm_search"]
    ref = next(e for e in events if e["kind"] == "verification-reference")
    assert ref["available"] == (match is not None)
    assert ref["matched"] == bool(match)
    assert engine.swarm_graph.path.with_name(
        "swarm-routing-verified.json"
    ).exists() == bool(match)
    assert "206" not in json.dumps([ref])
