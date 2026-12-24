import asyncio
from types import SimpleNamespace as NS

import pytest
from test_repair_routing import fake

from src.harness import crosscheck, stress

TASK = "def f(z) returns a float.\nf(z) accepts all nonempty real vectors."


def test_untrusted_scale():
    spec = stress.plan(TASK)
    assert stress.parse('[["scale",0]]', spec, review=True) is None
    assert stress.parse('[["scale",14]]', spec) is None
    assert stress.parse('[["scale",15]]', spec, review=True) is None
    assert stress.parse('[["scale",14]]', spec, review=True) == (("scale", 14),)
    assert stress.parse('[["nonfinite",20]]', spec, review=True) is None


def test_replacement_only_stress():
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")

    def check(code, review=True):
        return asyncio.run(
            stress.challenge(
                NS(prepare_probe_dependencies=copy_deps),
                stress.plan(TASK),
                "import numpy as np\ndef f(z):return " + code,
                review=review,
            )
        )

    assert check("np.max(np.abs(z))") == ()
    assert check("np.logaddexp(-z,0.)") == ()
    assert check("np.tanh(z)") == ()
    assert check("np.max(np.clip(abs(z),0.,1e80))", False) == ()
    assert ("scale", 14) in check("np.max(np.clip(abs(z),0.,1e80))")
    assert ("nonfinite", 14) in check("np.max(np.abs(z))*1e38")


@pytest.mark.parametrize(
    "reason,spare,expected",
    [
        ((("scale", 14),), True, "fixed"),
        ((("scale", 14),), False, "draft"),
        (None, True, "draft"),
        ((), True, "first"),
    ],
)
def test_one_budgeted_redirection(tmp_path, monkeypatch, reason, spare, expected):
    search = fake(tmp_path).search
    search.verification = NS(current=lambda _: True)
    search.digest_seen = lambda t: False
    search.mark_disputed = lambda _: None
    calls = []

    async def propose(*args, diagnosis):
        calls.append((args[-1], diagnosis))
        if not spare:
            search.capacity = lambda: 0
        return "someone", "first" if len(calls) == 1 else "fixed"

    async def assess(_, code, role):
        return reason if code == "first" else ()

    async def observe(code, role):
        return [1.0]

    async def evaluate(actor, code):
        search.passing.append(code)

    search.evaluate = evaluate
    monkeypatch.setattr(crosscheck, "propose", propose)
    monkeypatch.setattr(stress, "assess", assess)
    result = asyncio.run(
        stress.improve(
            search, NS(arrays=True), [1.0], "draft", (("nonfinite", 0),), observe
        )
    )
    assert result == expected
    assert len(calls) == (2 if expected == "fixed" else 1)
    if expected == "fixed":
        assert calls[0][0] == calls[1][0] and calls[0][1] != calls[1][1]
        assert any(e["kind"] == "stress-replan" for e in search.events)
    assert search.passing == ([] if expected == "draft" else [expected])


def test_overflow_is_not_itself_a_failure():
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")

    def check(code):
        return asyncio.run(
            stress.challenge(
                NS(prepare_probe_dependencies=copy_deps),
                stress.plan(TASK),
                "import numpy as np\ndef f(z):return " + code,
            )
        )

    assert check("z/np.hypot(z,2.)") == ()
    assert check("np.where(np.isinf(z*z),abs(z),np.sqrt(z*z))") == ()
    assert check("np.exp(-np.abs(z))") == ()
    assert check("np.zeros_like(z) + 0. * np.isinf(z*z)") == ()
    assert ("collapse", 5) in check("z/np.sqrt(4.+z*z)")
    # Legitimate underflow as the argument grows should not block a repair.
    assert check("1./(1.+np.sum(z*z))") == ()
    assert check("np.log1p(np.exp(-np.maximum(z,0))) + np.maximum(-z,0)") == ()
    assert check("np.where(z>0, 1/(1+np.exp(z)), 1.)") == ()
