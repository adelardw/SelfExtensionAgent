"""Public text-to-run contract. No network, model weights or operator credentials."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from test_swarm_search import Lab, Script

from src.coding.budget import budget_for
from src.coding.control import SessionControl
from src.coding.harness import CodingHarness
from src.coding.thread_chat import Reply, ThreadChat, project_checks
from src.coding.workflows import automatic_swarm
from src.harness.recursive import Candidate, Recursive
from src.runtime import hitl


def test_addressing_and_status_are_not_global_steering():
    c = SessionControl()
    c.snapshot = {"phase": "repair", "checks_passed": ["alpha"]}
    c.supervisor = SimpleNamespace(
        agents={
            "mind-1": {"role": "verify", "status": "thinking", "parent": "main"},
            "mind-2": {"role": "review", "status": "thinking", "parent": "mind-1"},
            "mind-3": {"role": "verify", "status": "done", "parent": "main"},
            "mind-4": {"role": "inspect", "status": "thinking", "parent": "main"},
        }
    )
    dialog = ThreadChat(print)
    for question in (
        "как дела?",
        "Что ты сейчас делаешь?",
        "статус",
        "Ну что?",
        "кто над чем работает?",
    ):
        assert "исправление" in dialog.receive(c, question)
    assert "никому" in dialog.receive(c, "передай mind-3: private")
    assert not c.history
    dialog.receive(c, "Передай проверяющему: Проверь API")
    assert not c.instructions() and not c.instructions("mind-4")
    assert c.instructions("mind-2")[0]["text"] == "Проверь API"
    c.supervisor.agents["mind-4"]["role"] = "verify"
    assert "несколько" in dialog.receive(c, "Проверяющему: private")
    assert len(c.history) == 1
    assert "mind-4" in dialog.receive(c, "ветке mind-4")
    assert c.instructions("mind-4")[0]["text"] == "private"
    assert c.version("mind-2") == 1
    dialog.receive(c, "почему так? Исправь это, не меняй API")
    assert c.version() == 1 and c.version("mind-2") == 2
    dialog.receive(c, "Поставь на паузу")
    assert c.pause


def test_inflight_dialogue_is_bounded_and_does_not_restart_the_actor(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    control = SessionControl()
    replies = []
    control.chat = ThreadChat(replies.append)
    calls = []

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            if schema is Reply:
                calls.append(messages)
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return Reply(answer="Отдельный ответ")
            if not self.n:
                control.chat.receive(control, "как дела?")
                control.chat.receive(control, "почему такой метод?")
                control.chat.receive(control, "объясни альтернативы")
            return await super().__call__(messages, schema, effort)

    model = Model(original="pass")
    cfg = automatic_swarm(
        {
            "model": "tiny",
            "checks": {"unit": ["unit"]},
            "planning": "adaptive",
            "max_turns": 5,
            "bounded_build": True,
            "orchestration": {
                "enabled": True,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 10,
                    "integration_calls": 6,
                    "consult_after": 0,
                },
            },
        }
    )
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=Lab)
    result = asyncio.run(engine.run("Create answer.txt and check it", control=control))
    assert result["status"] == "done" and result["required_checks"] == ["unit"]
    assert len(calls) == 1 and "альтернативы" in str(calls) and "метод" in str(calls)
    assert replies == ["Отдельный ответ"] and not control.history
    assert engine.token_budget.aux_calls == 1 and model.n == 3 and control.chat.closed


@pytest.mark.parametrize("mode", ["plan", "manual", "auto-accept"])
def test_chat_does_not_elevate_permissions(mode, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": mode})
    assert not project_checks("Fix module.py", {"pytest"})
    assert (
        automatic_swarm({"orchestration": {"enabled": True}, "swarm_search": "off"})[
            "swarm_search"
        ]
        == "off"
    )


@pytest.mark.parametrize(
    ("gain", "peer", "expected"),
    [
        (0, False, "isolated"),
        (0, True, "horizontal"),
        (1, False, "vertical"),
        (1, True, "both"),
    ],
)
def test_auto_topology(gain, peer, expected):
    c = Recursive(4, depth=2, width=2, exchange="auto")
    count = 0

    async def dispatch(parent, jobs):
        nonlocal count
        count += 1
        if count == 1:
            return [
                Candidate("a", "1", False, "AssertionError", gain),
                Candidate(
                    "b",
                    "2",
                    False,
                    "E ACTUAL: 1\nE DESIRED: 3" if peer else "AssertionError",
                ),
            ]
        return [Candidate("c", "3", True)] + [None] * (len(jobs) - 1)

    result = asyncio.run(
        c.solve(
            Candidate("main", "0", False, "AssertionError"),
            dispatch,
            capacity=lambda actor: 2 if actor == "main" or gain else 0,
        )
    )
    assert result.passed
    assert [r["selected"] for r in c.events if r["kind"] == "topology"] == [
        "isolated",
        expected,
    ]


@pytest.mark.parametrize("outcome", ["done", "paused"])
def test_live_http_thread_and_separate_task(tmp_path, monkeypatch, outcome):
    from src.coding import harness
    from src.interface import chat_store, server

    monkeypatch.setattr(server, "_RUNS", {})
    monkeypatch.setattr(chat_store, "_conn", None)
    monkeypatch.setenv("AGENT_CHATS_DB", ":memory:")
    seen = []
    gate = asyncio.Event()

    class Fake:
        def __init__(self, root):
            pass

        async def run(self, query, **kw):
            c = kw["control"]
            seen.append((query, c))
            await gate.wait()
            c.drain()
            return {
                "status": outcome,
                "final_answer": "finished " + query,
                "mode": "coding:verify",
                "plan": [],
                "changed": [],
                "checks_passed": [],
                "delegates": 0,
                "tools_used": [],
            }

    monkeypatch.setattr(harness, "CodingHarness", Fake)

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://localhost"
        ) as client:
            owner = {"user_id": "local", "thread_id": "one"}
            req = dict(
                **owner, query="first", task_mode="coding", workspace=str(tmp_path)
            )
            key = (await client.post("/chat", json=req)).json()["run_id"]
            path = f"/run/{key}"

            async def post(text, **extra):
                return await client.post(
                    path + "/message", json={**owner, "message": text, **extra}
                )

            assert (await post("bad", thread_id="two")).status_code == 404
            assert (await post("bad", user_id="other")).status_code == 404
            assert (await post("bad", target="main")).status_code == 422
            assert (await client.post("/chat", json=req)).status_code == 409
            assert (await post("Как дела?")).is_success
            assert (await post("Исправь тест")).is_success
            assert (await post("Следующая задача: second")).is_success
            assert (await post("Следующая задача: third")).is_success
            state = (await client.get("/chats/one")).json()
            assert state["active_run"] == key and state["cursor"] == 9
            assert len(state["messages"]) == 9
            assert (await client.get(path + "?since=9")).json()["messages"] == []
            run = server._RUNS[key]
            assert [r["text"] for r in run["control"].history] == ["Исправь тест"]
            run["status"] = "waiting"
            assert (await post("да")).status_code == 409
            run["status"] = "running"
            gate.set()
            await run["task"]
            assert (await post("late")).status_code == 409
            if outcome == "done":
                await server._RUNS[run["next_run"]]["task"]
                second = server._RUNS[run["next_run"]]
                await server._RUNS[second["next_run"]]["task"]
                assert [v[0] for v in seen] == ["first", "second", "third"]
                assert not seen[1][1].history
            else:
                assert "next_run" not in run and len(seen) == 1
            reopened = (await client.get("/chats/one")).json()
            assert not reopened["active_run"]
            assert reopened["thread"]["msg_count"] == len(reopened["messages"])
            assert [
                m["content"] for m in reopened["messages"] if m["role"] == "user"
            ] == ["first", "Как дела?", "Исправь тест", "Следующая задача: second", "Следующая задача: third"]

    asyncio.run(scenario())


def test_auto_shares_relevant_current_evidence_across_groups(tmp_path):
    from test_parallel_minds import setup
    from test_swarm_transfer import child

    o = setup(tmp_path)
    o.harness.config["swarm_exchange"] = "auto"
    path = tmp_path / "requirements.md"
    path.write_text("Only signed exports\n")
    a, b = child(o, "collect"), child(o, "build")
    publisher = child(o, "publish", a.id)
    consumer = child(o, "signed exports", b.id)
    private = child(o, "signed exports", context="isolated")
    source, dest = o.workspace(publisher), o.workspace(consumer)
    assert asyncio.run(
        source.execute(
            "share", {"path": "requirements.md", "start": 1, "end": 1}, readonly=True
        )
    )["ok"]
    assert o.cooperation(consumer, dest)["recent_findings"][0]["author"] == publisher.id
    assert o.supervisor.events[-1]["text"] == "horizontal"
    assert not o.cooperation(private, o.workspace(private))
    path.write_text("updated")
    assert not o.cooperation(consumer, dest)["recent_findings"]


def test_rescheduled_draft_inherits_new_global_requirement(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    control = SessionControl()
    control.chat = ThreadChat(print)
    control.chat.receive(control, "Не меняй публичный API")
    cfg = automatic_swarm(
        {
            "model": "tiny",
            "checks": {"unit": ["unit"]},
            "planning": "adaptive",
            "max_turns": 5,
            "bounded_build": True,
            "orchestration": {
                "enabled": True,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 12,
                    "integration_calls": 6,
                    "consult_after": 0,
                },
            },
        }
    )
    model = Script(proposals=["pass"] * 6)
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=Lab)
    result = asyncio.run(engine.run("Create answer.txt and check it", control=control))
    assert result["status"] == "done"
    assert model.packets[0]["human_steering"][0]["text"] == "Не меняй публичный API"


def test_side_question_never_uses_last_integration_call():
    c = SessionControl()
    messages = []
    chat = ThreadChat(messages.append)
    chat.receive(c, "Почему этот вариант?")
    engine = SimpleNamespace(control=c, token_budget=SimpleNamespace(auxiliary_left=0))
    asyncio.run(chat.answer(engine, "task", []))
    assert "Не удалось" in messages[0] and not c.pending and not chat.questions
