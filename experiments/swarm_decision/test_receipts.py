from dataclasses import replace

import pytest

from experiments.swarm_decision.receipts import STAGES, Event, View, append, recover
from src.harness.recovery import Journal

VERSIONS = {"goal": 1, "api": 1, "lib": 2, "acl": 1, "check": 2}


def offer(key, dependency):
    inputs = tuple((k, VERSIONS[k]) for k in ("goal", "acl", "check", dependency))
    return Event(key, "offer", "child", "parent", "claim", "advice", inputs, "ref")


def test_two_questions_and_crash_with_changed_input(tmp_path):
    db = tmp_path / "store"
    journal = Journal(db)
    args = ("run", "project-v1")
    a, b = offer("a", "api"), offer("b", "lib")

    def record(event, versions=VERSIONS):
        return append(journal, *args, event, versions, 10, reserve_for_close=2)

    for stage in STAGES:
        assert record(replace(a, stage=stage))
    assert record(b)
    assert not record(b)
    # Inject interruption after the charge but before the record.
    journal.reserve(args[0], 6, 8, 6)
    journal = Journal(db)
    used, tape, _, view = recover(journal, *args)
    assert (used, len(tape)) == (7, 6)
    changed = {**VERSIONS, "lib": 3}
    assert view.status(changed) == {"a": "verdict", "b": "stale"}
    with pytest.raises(ValueError, match="stale"):
        record(replace(b, stage="request"), changed)
    # Replan as a fresh handoff with new versions, old ID stays invalid.
    fresh = replace(b, handoff="c", inputs=tuple((k, changed[k]) for k, _ in b.inputs))
    assert record(fresh, changed)
    with pytest.raises(RuntimeError, match="exhausted"):
        record(replace(fresh, stage="request"), changed)
    used, _, _, view = recover(journal, *args)
    assert used == 8
    assert view.status(changed) == {"a": "verdict", "b": "stale", "c": "offer"}
    assert set(view.status({**changed, "acl": 2}).values()) == {"stale"}


def test_identity_and_stage_order():
    v = View()
    e = offer("a", "api")
    assert v.add(e)
    for conflict in [
        replace(e, stage="verdict"),
        replace(e, ref="other"),
        replace(e, stage="request", recipient="other"),
        replace(e, stage="request", inputs=()),
    ]:
        with pytest.raises(ValueError):
            v.add(conflict)
    assert v.status(VERSIONS) == {"a": "offer"}
    assert v.status({}) == {"a": "stale"}
