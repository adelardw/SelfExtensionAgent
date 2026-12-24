import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError
from test_openrouter_coding_model import completion_transport

from src.coding.model import OpenRouterModel, draft_text_transport
from src.coding.swarm_search import Draft
from src.harness.draft_channel import DraftChannel, receipt
from src.harness.peer_examples import public_delta
from src.harness.representation_runtime import challenge, plan


def test_syntax_drives_transport_but_never_task_credit(monkeypatch):
    ch = DraftChannel()
    log = []
    assert ch.choose("repair") == "default" and ch.choose("reason") == "text"
    for src, wire in [
        ("def f(): x=2 return x", "json_schema"),
        ("def f():\n    return 3", "text"),
    ]:
        req = completion_transport(
            monkeypatch,
            {
                "message": {"content": json.dumps({"content": src})},
                "finish_reason": "stop",
            },
            {"prompt_tokens": 10, "completion_tokens": 12, "cost": 0},
        )
        model = OpenRouterModel({"model": "cheap"})
        model.ready = True

        async def submit(model=model):
            return await model(
                [
                    {"role": "system", "content": "policy"},
                    {"role": "user", "content": "{}"},
                ],
                Draft,
                "low",
            )

        out = asyncio.run(
            ch.call(
                submit,
                ch.choose("repair"),
                "agent",
                lambda _, **kw: log.append(kw),
                lambda: True,
            )
        )
        assert out.content == src
        assert ("response_format" in req[0]) == (wire == "json_schema")
        assert log[-1]["wire"] == wire
        monkeypatch.undo()
    assert [row["status"] for row in log] == ["syntax", "parsed"]
    assert ch.choose("repair") == "text"
    assert "return" not in repr(log)


def test_no_cross_task_leaks_on_exception_or_steering():
    async def verify():
        ch = DraftChannel()

        async def call():
            assert draft_text_transport.get()
            return Draft.model_validate({})

        with pytest.raises(ValidationError):
            await ch.call(
                call, "text", "agent", lambda *_: pytest.fail(), lambda: False
            )
        assert not ch.bad and not ch.ok
        assert not draft_text_transport.get() and receipt.get() is None

    asyncio.run(verify())


def test_public_contrast_scope():
    s = NS(
        joint=NS(witnesses=True),
        o=NS(
            ws=NS(
                public_case_examples={
                    "a": {
                        "1": "assert f(1) == 1",
                        "2": "private",
                        "3": "assert " + ("x" * 111),
                    }
                }
            )
        ),
    )
    assert not public_delta(s, "b", {"1"}, set())
    assert not public_delta(s, "a", {"2", "3"}, set())
    assert public_delta(s, "a", {"1"}, set()) == {"fix": "f(1) == 1"}


def test_diagnostics_do_not_consume_missing_or_stale_controls(monkeypatch):
    async def invoke(op):
        return await op()

    control = NS(pending=False, version=lambda: 0, deadline_at=None, call=invoke)
    s = NS(
        o=NS(
            ws=NS(),
            harness=NS(
                config={"public_case_examples": {"x": {"1": "assert f([1]) == 1"}}}
            ),
            control=control,
        ),
        hierarchy=NS(graph=NS(plan={"x": {"outputs": ["f.py"]}})),
        verification=True,
        rep_left=2,
        record=lambda *a, **kw: None,
    )
    s.representations = plan(s, "Implement f(items). Items may be one-pass iterators.")
    assert len(s.representations["x"][1]) == 2

    async def mismatch(*_):
        return False

    monkeypatch.setattr("src.harness.representation_runtime.run_one", mismatch)

    def run():
        return asyncio.run(
            challenge(s, "x", "f.py", "def f(items): return len(items)", "a")
        )

    monkeypatch.setattr("src.runtime.hitl.full_auto", lambda: False)
    assert run() is None and s.rep_left == 2
    monkeypatch.setattr("src.runtime.hitl.full_auto", lambda: True)
    monkeypatch.setattr("src.runtime.hitl.is_plan", lambda: True)
    assert run() is None and s.rep_left == 2
    monkeypatch.setattr("src.runtime.hitl.is_plan", lambda: False)
    assert run() is False and s.rep_left == 1
    control.pending = True
    assert run() is None and s.rep_left == 1


def test_local_replay_cannot_calibrate_provider():
    ch = DraftChannel()
    log = []

    async def replay():
        return Draft(content="def f(): return 42")

    asyncio.run(
        ch.call(replay, "default", "x", lambda _, **kw: log.append(kw), lambda: True)
    )
    assert not ch.ok and not ch.bad
    assert log[0]["status"] == "parsed" and "wire" not in log[0]
    assert ch.choose("repair", single=True) == "text"
