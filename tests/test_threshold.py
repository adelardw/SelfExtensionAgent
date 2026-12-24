import asyncio
from types import SimpleNamespace as NS

import pytest

from src.harness.body_edit import Region
from src.harness.failure_feedback import Feedback
from src.harness.threshold import propose

REGION = Region("meter.py", "def charge(x):\n", "    return x", "    ")
BODY = "    if x <= 0:\n        raise ValueError\n    return x"


@pytest.mark.parametrize("example,success", [(-3, True), (-9, False)])
def test_recovery_checks_adjacent_inputs(example, success):
    disputed, events = [], []
    s = NS(
        path=REGION.path, expected=True,
        router=NS(recovery=NS(select=lambda *args: "local")),
        checks=["suite"], old=REGION.old, record=lambda kind, **data: events.append(kind),
        task=f"charge({example}) raises ValueError.", current=lambda: True,
        digest_seen=lambda _: False, passing=[], failed=[], mark_disputed=disputed.append,
        materialize=lambda src: REGION.prefix + src,
    )

    async def evaluate(label, variant):
        assert variant == BODY.replace("<= 0", f"<= {example}")
        scope = {}
        exec(s.materialize(variant), scope)
        for x in range(-10, 4):
            try:
                result = scope["charge"](x)
            except ValueError:
                if x > -3:
                    return
            else:
                if x <= -3 or result != x:
                    return
        s.passing.append(variant)

    s.evaluate = evaluate
    feedback = Feedback(s, REGION)
    feedback.observations[BODY] = {}
    feedback.left = 1
    result = asyncio.run(feedback.isolate("main", BODY))
    assert bool(result) == bool(disputed) == success
    assert feedback.left == 0 and events == ["repair-threshold"]


@pytest.mark.parametrize("task", [
    "charge(unknown()) raises ValueError.", "other(-3) raises ValueError.",
    "charge(-3) raises TypeError.", "charge(-3) raises ValueError.\ncharge(-4) raises ValueError.",
])
def test_abstain(task):
    assert propose(REGION, BODY, task) is None


def test_excerpt():
    text = "with pytest.raises(ValueError):\n    charge(42)"
    assert propose(REGION, BODY.replace("<=", ">="), "", text) == BODY.replace("<= 0", ">= 42")
