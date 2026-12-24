import asyncio
from types import SimpleNamespace as NS

import pytest

from src.harness import stress

TASK = "def f(z) returns a vector with Euclidean norm one.\nf(z) accepts all nonempty real vectors."


def test_output_law_requires_explicit_promise():
    for phrase in ("Euclidean norm one", "unit L2 norm", "L2 norm of 1"):
        assert stress.plan(TASK.replace("Euclidean norm one", phrase)).unit
    for desc in (
        "may return a vector with unit norm",
        "returns a vector with Euclidean norm 1.5",
        "returns a vector with unit norm if the interval is open",
        "returns the length of the input (a vector with unit norm)",
        "returns a vector with unit weight",
    ):
        spec = stress.plan(
            TASK.replace("returns a vector with Euclidean norm one", desc)
        )
        assert not spec.unit
        assert stress.parse('[["unit",0]]', spec) is None


def test_silent_finite_collapse():
    from experiments.field_trial.checks import copy_deps
    from experiments.field_trial.sources import DATA

    if not (DATA / "ml-deps/sklearn").is_dir():
        pytest.skip("Optional field trial wheels missing")

    def check(code):
        return asyncio.run(
            stress.challenge(
                NS(prepare_probe_dependencies=copy_deps),
                stress.plan(TASK),
                "import numpy as np\ndef f(z):\n " + code,
            )
        )

    assert check("z=z/np.max(np.abs(z)); return z/np.linalg.norm(z)") == ()
    signals = check("n=np.linalg.norm(z); return z/n if n else z")
    assert ("unit", len(stress.SCALES) - 1) in signals
    assert ("unit", len(stress.SCALES) - 2) in signals


def test_sensitivity_reuses_only_public_examples():
    source = "def f(z):return z>0\ndef g(z):return z+1"
    for public in (
        "assert f(k)==2",
        "assert f(1)==True\nassert g(0)==1",
        "assert f(0)==False\n" * 7,
        "assert f(eval('0'))==False",
    ):
        assert not stress.controls(source, public)
    assert not stress.controls("import os\n" + source, "assert f(0)==False")


def test_sensitivity_is_advisory_and_does_not_infer_domain():
    from src.harness.crosscheck import compare, fingerprint
    from src.harness.probes import probe

    source = "def f(z):return z>0"

    async def attempt(public, stale=False):
        events, disputes = [], []

        async def execute(*args, **kwargs):
            return {"ok": True, "output": "file\n" + public}

        async def call(fn):
            result = await fn()
            if stale:
                search.current = lambda: False
            return result

        search = NS(
            stress=True,
            task="def f(z) returns a flag.",
            contract=("a.py",),
            path="a.py",
            o=NS(ws=NS(execute=execute), control=NS(call=call, deadline_at=None)),
            current=lambda: True,
            verification=NS(current=lambda s: True, fixture=("public.py", "hash")),
            probe_candidate=probe,
            mark_disputed=disputes.append,
            record=lambda kind, **data: events.append((kind, data)),
        )
        assert await compare(search, source) == source
        assert events[0][0] == "public-sensitivity"
        return events[0][1], disputes

    event, disputes = asyncio.run(attempt("assert f(1)==True"))
    assert event["survived"] == 1 and disputes == [fingerprint(source)]
    event, disputes = asyncio.run(attempt("assert f(0)==False"))
    assert event["killed"] == 1 and not disputes
    for public, stale in [("assert f(0)==True", False), ("assert f(1)==True", True)]:
        event, disputes = asyncio.run(attempt(public, stale))
        assert not event["baseline"] and not disputes
