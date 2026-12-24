"""Regression cases for bounded challenge selection and conservative repair credit."""

import asyncio
import hashlib
from types import SimpleNamespace as NS

import pytest

from src.harness.probes import Report, probe
from src.harness.verification import Verification, eligible, generate, mutations


def panel(name="f", prop="permutation invariant"):
    return generate(
        f"def {name}(x)\n{name}(x) is {prop} for all nonempty integer lists.", ""
    )


@pytest.mark.parametrize(
    ("prop", "expression"),
    [
        ("permutation invariant", "sum((a-b)**2 for a,b in zip(x,x[1:]+x[:1]))"),
        ("permutation equivariant", "[x[i-1]+x[(i+1)%len(x)] for i in range(len(x))]"),
        ("positive scale invariant", "sum(x)%2"),
        ("permutation invariant", "sum(x) if len(x)<=4 else x[0]"),
    ],
)
def test_counterexamples_outside_rotations_and_small_seeds(prop, expression):
    laws = panel(prop=prop)
    assert 5 < len(laws[0].inputs) <= 14
    assert max(len(case[1]) for case in laws[0].inputs) <= 12
    report = asyncio.run(probe("def f(x): return " + expression, laws))
    assert report.failed == {laws[0].label} and report.witnesses


def test_mutation_budget_is_shared_across_functions():
    text = "def a(x): return x+1 if x>0 else x-1\ndef b(x): return x*2"
    assert [name for name, _ in mutations(text, {"a", "b"})] == ["a", "b"]
    assert not list(mutations(text, {"a"}, limit=0))


def calibrate(source, laws, check=probe, report=None, obligations=()):
    digest = hashlib.sha256(source.encode()).hexdigest()
    stats = {}
    verifier = Verification(panel=laws, loaded=True, obligations=set(obligations))
    control = NS(
        version=lambda: 0,
        pause=False,
        expired=lambda: False,
        is_cancelled=lambda _: False,
        deadline_at=None,
    )
    search = NS(
        o=NS(control=control, ws=NS(revision=1)),
        verification=verifier,
        contract=("solution.py", "", {"public"}, ()),
        router=NS(pending=(digest, "winner"), attempts=[NS(winners={"winner"})]),
        probe_candidate=check,
        record=lambda kind, **fields: stats.update(fields),
    )
    if report is None:
        report = asyncio.run(verifier.verify(search, source, "live"))
        assert report and not report.failed and not report.inconclusive
    asyncio.run(verifier.calibrate(search, source, (laws,), report))
    return eligible(search, "solution.py", digest), stats


def test_control_only_detection_cannot_be_subsidized_by_other_mutant():
    laws = generate("Inputs may be single-pass.\ndef f(x)", "assert f([1])==1")
    source = "def f(x):return 0+1 if isinstance(x,list) else 0+1"
    admitted, stats = calibrate(source, laws)
    assert stats["detected"] == stats["attempted"] == 2
    assert stats["additional"] == 1 and not admitted


def test_uncovered_function_prevents_full_credit():
    # The first function has mutations that the property catches. The second
    # has no mutable AST site. Its presence must not be hidden by that success.
    source = "def f(x):return x[0]-x[0]\ndef g(x):return sum(x)"
    admitted, stats = calibrate(source, panel() + panel("g"))
    assert stats["target_functions"] == 2 and stats["covered_functions"] == 1
    assert stats["additional"] == 1 and not admitted


def test_missing_original_or_mutant_verdict_never_counts_as_evidence():
    laws = panel() + panel(prop="translation invariant")
    source = "def f(x):return x[0]-x[0]"
    partial = Report(frozenset({laws[0].label}), frozenset(), ())
    assert not calibrate(source, laws, report=partial)[0]

    async def incomplete(mutant, checks):
        return Report(frozenset(), frozenset({checks[0].label}), ())

    passed = Report(frozenset(law.label for law in laws), frozenset(), ())
    admitted, stats = calibrate(source, laws, check=incomplete, report=passed)
    assert stats["unavailable"] == 1 and not admitted
