import asyncio
import json
import random
from itertools import combinations
from types import SimpleNamespace as NS

import pytest
import test_crosscheck as suite
from test_repair_routing import fake

from src.harness import crosscheck, stress
from src.harness import information as info

SOURCE = "import numpy as np\ndef f(x): return np.sqrt(1+x*x)  # keep"
TASK = "def f(x) returns a vector of square roots of one plus each square.\nf(x) accepts all nonempty real vectors."


def test_optimum_against_brute_force():
    rng = random.Random(26)
    inputs = [[k] * k for k in range(1, 8)]
    for _ in range(120):
        rows = [[rng.choice([None, 1, 2, 3]) for _ in inputs] for _ in range(5)]
        limit = rng.randint(1, 45)
        minimum = rng.randint(1, 2)
        choices = []
        for n in range(minimum, 3):
            for ix in combinations(range(len(inputs)), n):
                cost = len(json.dumps([inputs[j] for j in ix]))
                known = [
                    {
                        (p, q)
                        for p, q in combinations(range(len(rows)), 2)
                        if None not in (rows[p][j], rows[q][j])
                        and rows[p][j] != rows[q][j]
                    }
                    for j in ix
                ]
                if all(known) and cost <= limit:
                    choices.append((-len(set.union(*known)), cost, ix))
        got = info.select(
            inputs, rows, reversed(range(len(inputs))), minimum=minimum, budget=limit
        )
        assert ((-got.separated, got.cost, got.indices) if got else None) == min(
            choices, default=None
        )


def test_select_nonredundant_only():
    inputs = [[1], [2], [3, 4]]
    rows = [[0, 0, 0], [1, 1, 1], [0, 0, 1], [1, 1, 0]]
    assert info.select(inputs, rows, [1, 0, 2]) == info.Plan((0, 2), 6, 6, 13)
    assert info.select(inputs, rows[:2], [1, 0, 2]).indices == (0,)
    assert info.select(inputs, rows[:2], [1, 0, 2], minimum=2).indices == (0, 1)
    assert info.select([[1]], [[None], [0]], [0]) is None
    assert info.select([[1]], [[0.0], [1.0e-10]], [0]) is None
    assert info.select([[1]], [[0], [1]], [0], budget=4) is None
    with pytest.raises(ValueError):
        info.select(inputs, [[1]], [0])


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("np.linalg.norm(x)", "np.hypot.reduce(x)"),
        ("np.sqrt(np.square(x)+x**2)", "np.hypot(x, x)"),
        ("np.log(np.exp(x)+np.exp(-x))", "np.logaddexp(x, -x)"),
        ("np.log(1+np.exp(-x))", "np.logaddexp(0.0, -x)"),
        ("np.log1p(np.exp(x))", "np.logaddexp(0.0, x)"),
    ],
)
def test_identities(expr, expected):
    text = SOURCE.replace("np.sqrt(1+x*x)", expr).replace("return", "π = 0; return")
    assert info.rewrite(text, "f") == text.replace(expr, expected)


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("1+x*x", "1+x*x*x"),
        SOURCE.replace("1+x*x", "x+x**2"),
        SOURCE.replace("return", "np=x;return"),
        SOURCE.replace("return", "x=x[0];return"),
        SOURCE.replace("return", "return np.linalg.norm(x,ord=1) #"),
        SOURCE.replace("return", "return np.linalg.norm(x,axis=0) #"),
        SOURCE.replace("numpy", "os"),
        SOURCE.replace("np.sqrt", "sqrt"),
        SOURCE.replace("return", "print(1)\n@invalid"),
    ],
)
def test_abstain(source):
    assert info.rewrite(source, "f") is None


def build(tmp_path):
    s = fake(tmp_path).search
    s.o.model = NS()
    s.verification = NS(current=lambda _: True, fixture=("public.py", "hash"))
    s.capacity = lambda *args: 0
    s.contract = (s.path,)
    s.stress = s.information = True
    s.task = TASK
    s.digest_seen = lambda x: False
    s.disputes = set()
    s.mark_disputed = s.disputes.add

    async def evaluate(actor, code):
        s.passing.append(code)

    s.evaluate = evaluate
    return s


def test_assign_on_measured_availability(tmp_path):
    s = build(tmp_path)
    history = crosscheck.Availability(s, NS(arrays=False))
    assert info.assignment(s, history, True) == "retain"
    s.capacity = lambda: 1
    assert info.assignment(s, history, True) == "prediction"
    assert info.assignment(s, history, False) == "implementation"
    history.observe(s, "prediction", False, 500)
    history = crosscheck.Availability(s, NS(arrays=False))
    assert info.assignment(s, history, True) == "implementation"
    s.o.parent_reserve = 20000
    assert info.assignment(s, history, True) == "retain"


@pytest.mark.parametrize(
    "reason",
    ["unavailable", "stale", "ordinary", "tail", "required", "duplicate", "none"],
)
def test_acceptance_gates(tmp_path, monkeypatch, reason):
    s = build(tmp_path)

    async def observe(code, role):
        if reason == "unavailable":
            return None
        if reason == "stale":
            s.current = lambda: False
        return [2.0 if reason == "ordinary" else 1.0]

    async def assess(*args):
        return {"tail": (("precision", 2),), "none": None}.get(reason, ())

    async def reject(*args):
        pass

    if reason == "required":
        s.evaluate = reject
    s.digest_seen = lambda _: reason == "duplicate"
    monkeypatch.setattr(stress, "assess", assess)
    assert asyncio.run(info.stabilize(s, NS(name="f"), [1.0], SOURCE, observe)) is None
    assert not s.passing


def test_zero_worker_real_sandbox(tmp_path):
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")
    s = build(tmp_path)

    async def execute(*args, **kwargs):
        return {
            "ok": True,
            "output": "fixture\nassert np.allclose(f(np.array([0.])),[1.])",
        }

    async def call(fn):
        return await fn()

    s.o.control.call = call
    s.o.ws.execute = execute
    s.o.ws.prepare_probe_dependencies = copy_deps
    result = asyncio.run(crosscheck.compare(s, SOURCE))
    assert result == SOURCE.replace("np.sqrt(1+x*x)", "np.hypot(1.0, x)"), s.events
    assert s.passing == [result]
    assert s.disputes == {crosscheck.fingerprint(t) for t in (SOURCE, result)}
    assert not any(e["kind"] == "branch" for e in s.events)
    assert asyncio.run(crosscheck.compare(s, result)) == result
    assert len(s.passing) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_live_flow(tmp_path, monkeypatch, enabled):
    build_engine = suite.CodingHarness

    def configure(*args, **kw):
        kw["config"]["swarm_information"] = True
        return build_engine(*args, **kw)

    monkeypatch.setattr(suite, "CodingHarness", configure)
    text, events, packets = suite.trial(
        tmp_path, monkeypatch, (suite.REF, suite.GOOD), enabled=enabled
    )
    if not enabled:
        assert text == suite.WRONG and not packets
        return
    assert text == suite.GOOD, events
    assert len(packets) == 2
    event = next(e for e in events if e["kind"] == "information-plan")
    assert event["separated_pairs"] > 0
    assert event["context_bytes"] == len(json.dumps(packets[1]["disputed_inputs"]))
    for code in (suite.WRONG, suite.REF, suite.GOOD):
        assert code not in json.dumps(packets)
    assert not any(e["kind"] == "repair-feedback" and e["won"] for e in events)


def test_must_be_same_component_on_both_scales():
    assert info._lost_component([0.0], [1.0e-51], [0.0], [1.0e-52])
    assert not info._lost_component([0.0, 1.0], [2.0, 1.0], [1.0, 0.0], [1.0, 2.0])
    assert not info._lost_component([0.0], [1.0], [0.0], [-1.0])
    assert not info._lost_component([0.0], [1.0], [0.0], [])
    assert not info._lost_component(0.0, 2.0, None, 2.0)
    assert not info._lost_component(0.0, 1.0e-310, 0.0, 2.0e-310)


def test_weighted_terms_and_imports():
    s = '"""doc"""\nfrom math import sqrt\nimport numpy as np\ndef f(x):\n x=np.asarray(x,dtype=float)\n return np.log(np.exp(x)*0.37 + 2.5*np.exp(-x))'
    result = info.rewrite(s, "f")
    assert (
        result
        and "logaddexp" in result
        and "np.log(0.37)" in result
        and "np.log(2.5)" in result
    )
    for bad in [
        s.replace("0.37", "-0.37"),
        s.replace("2.5", "0."),
        s.replace("sqrt", "sqrt as np"),
        s.replace("np.asarray(x", "np.asarray(x[0]"),
    ]:
        assert info.rewrite(bad, "f") is None


def test_silent_loss_with_no_spare_worker(tmp_path):
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")
    s = build(tmp_path)
    s.task = "def f(x) returns a scalar Euclidean norm.\nf(x) accepts all nonempty real vectors."
    # This candidate divides by a norm which overflows inside BLAS even
    # without a Python warning. Select a finite output in both branches.
    code = "import numpy as np\ndef f(x):\n x=np.asarray(x,dtype=float)\n return x/max(2.,np.linalg.norm(x))"
    s.task = s.task.replace(
        "a scalar Euclidean norm", "the input divided by max(2, its Euclidean norm)"
    )

    async def execute(*args, **kwargs):
        return {
            "ok": True,
            "output": "fixture\nassert np.allclose(f(np.array([1.])),[0.5])",
        }

    async def call(fn):
        return await fn()

    s.o.control.call = call
    s.o.ws.execute = execute
    s.o.ws.prepare_probe_dependencies = copy_deps
    result = asyncio.run(crosscheck.compare(s, code))
    assert result == code.replace("np.linalg.norm(x)", "np.hypot.reduce(x)"), s.events
    assert crosscheck.fingerprint(result) in s.disputes
    assert crosscheck.fingerprint(code) in s.disputes


def test_cancellation_rewrite():
    code = SOURCE.replace("x*x)", "x*x) - 1")
    assert "x * (x / (np.hypot(1.0, x) + 1.0))" in info.rewrite(code, "f")
    assert " - 2" in info.rewrite(code.replace(" - 1", " - 2"), "f")


@pytest.mark.parametrize(
    "reason", ["deadline", "cancel", "no-output", "one-loss", "unchanged"]
)
def test_contrast_abstains(tmp_path, monkeypatch, reason):
    s = build(tmp_path)

    async def call(fn):
        return await fn()

    s.o.control.call = call

    async def probe(search, spec, code, role):
        if reason == "deadline":
            pytest.fail("spent integration reserve")
        if reason == "cancel":
            s.current = lambda: False
        if reason == "no-output":
            return None
        return [
            float(i % 2 == 0 and code != SOURCE and reason == "one-loss")
            for i in range(len(spec.inputs))
        ]

    if reason == "deadline":
        s.o.control.deadline_at = 1.0
    monkeypatch.setattr(crosscheck, "measure", probe)
    spec = crosscheck.panel(TASK, "assert np.allclose(f(np.array([0.])),[1.])")
    assert asyncio.run(info.investigate(s, spec, SOURCE)) is None
    assert not s.disputes
