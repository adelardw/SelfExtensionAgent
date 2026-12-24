import asyncio
from types import SimpleNamespace

import pytest

from src.harness.edge_lattice import EdgeLattice
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive


@pytest.mark.parametrize(
    "bad,blocked,incomplete,expected",
    [
        ({0}, False, False, "w1"),
        ({0}, True, False, "main"),
        ({0}, False, True, "main"),
        ({2}, False, False, "main"),
        ({0, 1}, False, False, "main"),
    ],
)
def test_last_slot_residual(bad, blocked, incomplete, expected):
    search = SimpleNamespace(checks=[0, 1, 2], contract_checks={}, trace=[])
    f = Feedback(search)
    c = Recursive(
        3, depth=2, width=2, exchange="auto", lattice=EdgeLattice(), evidence_flow=True
    )
    c.feedback = f
    c.shareable = lambda a: not blocked or a != "w1"

    def row(actor, failed, error):
        search.contract_checks[actor] = (set(search.checks) - failed, failed)
        return Candidate(actor, actor, False, error, 3 - len(failed))

    main = row("main", {0, 1}, "TypeError")
    child = row("w1", bad, "KeyError")
    if incomplete:
        f.incomplete.add("w1")
    parents = []

    async def dispatch(parent, jobs):
        parents.append(parent)
        if len(parents) == 1:
            return [child, row("w2", {0, 1, 2}, "ValueError")]
        return [None] * len(jobs)

    result = asyncio.run(c.solve(main, dispatch, capacity=lambda _: 3))
    assert parents == ["main", expected]
    assert result is None and f.best is None and c.left == 0
    assert (any(e["kind"] == "residual-branch" for e in c.events)) == (expected == "w1")


def test_local_threshold_only_uses_public_exception_arguments():
    from experiments.release_replay.bounds import limits

    body = "if a <= 0 or b <= 0:\n    raise ValueError\nreturn a + b"
    public = ("with raises(ValueError):\n    f([0], [-4])", "assert f(5, 6) == 11")
    assert list(limits(body, public)) == [
        "if a <= -4 or b <= -4:\n    raise ValueError\nreturn a + b"
    ]
    assert not list(limits(body.replace("raise ValueError", "return 1"), public))
    assert not list(limits(body, public[1:]))
