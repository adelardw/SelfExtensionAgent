"""Runtime tests use the shared model interface. No provider or user data."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from test_swarm_search import Lab, Script

from src.coding.budget import budget_for, token_scope
from src.coding.control import SessionControl
from src.coding.harness import CodingHarness
from src.coding.semantic_router import Selection
from src.coding.supervisor import Supervisor
from src.coding.thread_chat import ThreadChat
from src.interface import chat_store
from src.interface.thread_jobs import Jobs
from src.runtime import hitl


@pytest.fixture
def lane(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_store, "_conn", None)
    monkeypatch.setenv("AGENT_CHATS_DB", str(tmp_path / "chat.db"))
    req = SimpleNamespace(
        workspace=str(tmp_path),
        execution="auto",
        reasoning="low",
        query="Build importer",
        resume=False,
        user_id="test",
    )
    jobs = Jobs("one", req)
    jobs.begin(req)
    return jobs, req


def test_persistent_lane_and_cas(lane):
    jobs, req = lane
    session = jobs.session
    jobs.edit([("enqueue", "", "Test API"), ("enqueue", "", "Review")])
    a, b = jobs.cards()
    jobs.edit(
        [
            ("amend", b["id"], "Include CLI"),
            ("prioritize", b["id"], ""),
            ("drop", a["id"], ""),
        ]
    )
    jobs.finish(False)
    db = chat_store._conn
    db.close()
    chat_store._conn = None
    restored = Jobs("one", req)
    req.query = "продолжай"
    restored.begin(req)
    assert req.query == "Build importer" and req.resume and session == restored.session
    with pytest.raises(ValueError):
        jobs.finish(True)
    assert restored.finish(True)["text"] == "Review\nInclude CLI"
    assert restored.session != session
    req.execution = "plan"
    assert "другими настройками" in Jobs("one", req).begin(req)
    req.user_id = "other"
    with pytest.raises(ValueError):
        Jobs("one", req)
    chat_store.delete_thread("one")
    assert not Jobs("one", req).state


class Model(Script):
    def __init__(self, *routes):
        super().__init__(original="pass")
        self.routes = iter(routes)
        self.received = []
        self.hook = None

    async def bounded_call(self, messages, schema, effort, cap):
        assert schema is Selection and effort == "low" and cap <= 512
        self.received.append(json.loads(messages[-1]["content"]))
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        if self.hook:
            self.hook()
        return Selection(routes=next(self.routes))


async def route(tmp_path, jobs, texts, *routes, hook=None, exhaust=False, busy=False):
    c = SessionControl()
    model = Model(*routes)
    c.supervisor = Supervisor(tmp_path, c, model, False)
    replies = []
    c.chat = ThreadChat(replies.append, jobs=jobs)
    c.scheduler = SimpleNamespace(nodes={}, slots=asyncio.Semaphore(0 if busy else 1))
    for key, role, parent in [
        ("mind-1", "inspect", "main"),
        ("mind-2", "verify", "mind-1"),
        ("mind-3", "review", "main"),
    ]:
        c.supervisor.register(key, role, "private transcript")
        c.supervisor.agents[key].update(parent=parent, status="running")
        c.scheduler.nodes[key] = SimpleNamespace(
            context="isolated", task="private goal", mode=role, generation=0
        )
    if hook:
        model.hook = lambda: hook(c)
    with token_scope(20000) as budget:
        budget.protect(model, calls=6 if exhaust else 12, main=6, tokens=50, usd=0)
        c.chat.bind(
            SimpleNamespace(
                control=c, supervisor=c.supervisor, model=model, token_budget=budget
            ),
            "Build importer",
        )
    # Simulate the ASGI request arriving outside the engine context.
    for text in texts:
        c.chat.receive(c, text)
        await asyncio.wait_for(c.chat.flush(), 2)
    assert budget.aux_calls == len(model.received)
    assert "private" not in str(model.received)
    return c, model, replies


def test_scope_and_multiple_intents(tmp_path, lane):
    jobs, _ = lane
    c, m, _ = asyncio.run(
        route(
            tmp_path,
            jobs,
            ["Пусть изучающие код проверят кэш. Потом отдельно добавь отчёт."],
            "focus:mind-1,enqueue",
        )
    )
    assert not c.instructions() and not c.instructions("mind-3")
    assert c.instructions("mind-2")[0]["text"] == "Пусть изучающие код проверят кэш."
    assert jobs.cards()[0]["goal"] == "Потом отдельно добавь отчёт."
    assert len(m.received) == 1


@pytest.mark.parametrize(
    "text,decision",
    [
        ("Проверь кэш. Позже отдельно сделай отчёт.", "focus:mind-77,enqueue"),
        ("Не останавливай проверку", "stop_branch:mind-2"),
        ("Пусть поработают", "delegate"),
        ("Для них нужно другое решение", "enqueue"),
        ("Сделай вывод. Сохрани тесты.", "update"),
        ("Передай им то же самое", "update"),
        ("Уточнение к заданию", "update:mind-1"),
        ("Просто беседуем", "run"),
    ],
)
def test_bad_proposals_never_become_global_updates(tmp_path, lane, text, decision):
    jobs, _ = lane
    c, _, out = asyncio.run(route(tmp_path, jobs, [text], decision))
    assert "Уточните" in out[-1]
    assert (
        not c.history
        and not jobs.cards()
        and not c.cancelled_agents
        and not c.chat.groups
    )


def test_changed_target_and_reserve(tmp_path, lane):
    jobs, _ = lane
    c, _, out = asyncio.run(
        route(
            tmp_path,
            jobs,
            ["Кто занят кодом, проверьте импорт"],
            "focus:mind-1",
            hook=lambda c: c.supervisor.agents["mind-1"].update(status="done"),
        )
    )
    assert not c.history and "Уточните" in out[-1]
    c, m, out = asyncio.run(
        route(tmp_path, jobs, ["Возьми другую библиотеку"], exhaust=True)
    )
    assert not m.received and not c.history and "Уточните" in out[-1]


def test_clarify_and_stop_subtree(tmp_path, lane):
    jobs, _ = lane
    c, m, _ = asyncio.run(
        route(
            tmp_path,
            jobs,
            [
                "Нужно проверить пробелы",
                "Как дела?",
                "Тем кто занят кодом",
                "Останови mind-1",
            ],
            "clarify",
            "focus:mind-1",
            "stop_branch:mind-1",
        )
    )
    assert "Нужно проверить пробелы" in str(m.received[1])
    assert c.instructions("mind-2")[0]["text"].startswith("Нужно проверить пробелы")
    assert c.is_cancelled("mind-2") and not c.is_cancelled("mind-3") and not c.pause


def test_explicit_queue_request_does_not_wait_for_busy_model(tmp_path, lane):
    jobs, _ = lane
    _, m, replies = asyncio.run(route(tmp_path, jobs, ["Отдельно сделай отчёт"], busy=True))
    assert jobs.cards()[0]["goal"] == "Отдельно сделай отчёт"
    assert replies and not m.received


def test_queue_edits_in_chat(tmp_path, lane):
    jobs, _ = lane
    jobs.edit([("enqueue", "", "Make docs"), ("enqueue", "", "Design icons")])
    a, b = jobs.cards()
    c, m, _ = asyncio.run(
        route(
            tmp_path,
            jobs,
            ["Иконки нужны цветные", "Сначала " + b["id"], "Убери " + a["id"]],
            "amend:" + b["id"],
        )
    )
    assert len(m.received) == 1 and not c.history
    assert [row["goal"] for row in jobs.cards()] == [
        "Design icons\nИконки нужны цветные"
    ]


def test_real_harness_rejects_stale_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    c = SessionControl()
    replies = []
    c.chat = ThreadChat(replies.append)

    class Actor(Model):
        async def __call__(self, messages, schema, effort):
            if not self.received:
                c.chat.receive(c, "Важно сохранить существующие проверки")
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": "stale.txt", "content": "bad"},
                    }
                )
            return await super().__call__(messages, schema, effort)

    model = Actor("update")
    cfg = {
        "model": "tiny",
        "checks": {"unit": ["unit"]},
        "planning": "adaptive",
        "required_checks": ["unit"],
        "max_turns": 6,
        "bounded_build": True,
        "orchestration": {
            "enabled": True,
            "local_slots": 1,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 6,
                "consult_after": 0,
            },
        },
    }
    engine = CodingHarness(tmp_path, model=model, config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        asyncio.wait_for(engine.run("Create answer.txt and check it", control=c), 4)
    )
    assert result["status"] == "done" and not (tmp_path / "stale.txt").exists()
    assert c.version() == 1 and engine.token_budget.aux_calls == 1 and not c._inflight


def test_text_dispatch_creates_real_isolated_children(tmp_path, monkeypatch):
    from src.coding.supervisor import _active

    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})
    c = SessionControl()
    notices = []
    c.chat = ThreadChat(notices.append)

    class Actor(Model):
        requested = False

        async def __call__(self, messages, schema, effort):
            if _active.get() != "main":
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return schema.model_validate(
                    {"action": "finish", "summary": "independent inspection"}
                )
            if not self.requested:
                self.requested = True
                c.chat.receive(c, "Создай подрой для анализа совместимости")
                return schema.model_validate({"action": "finish", "summary": "stale"})
            return await super().__call__(messages, schema, effort)

    cfg = {
        "model": "tiny",
        "planning": "adaptive",
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "max_turns": 9,
        "max_delegates": 1,
        "bounded_build": True,
        "orchestration": {
            "enabled": True,
            "max_nodes": 5,
            "max_branches": 3,
            "local_slots": 1,
            "delegation_min_observations": 0,
            "decision": {"max_calls": 0},
            "allocation": {"enabled": False},
        },
    }
    engine = CodingHarness(tmp_path, model=Actor(), config=cfg, workspace_factory=Lab)
    result = asyncio.run(
        asyncio.wait_for(engine.run("Create answer.txt and check it", control=c), 5)
    )
    assert result["delegates"] == 1, notices
    children = [node for node in c.scheduler.nodes.values() if node.parent]
    assert len(children) == 2, notices
    assert all(
        node.context == "isolated" and not {"edit", "write", "accept"} & node.tools
        for node in children
    )
    assert result["status"] == "done"


def test_http_recovery_requires_text_and_keeps_job_identity(tmp_path, monkeypatch):
    import httpx

    from src.coding import harness
    from src.interface import server

    monkeypatch.setattr(server, "_RUNS", {})
    monkeypatch.setattr(server, "_CODING_LOCKS", {})
    monkeypatch.setattr(chat_store, "_conn", None)
    monkeypatch.setenv("AGENT_CHATS_DB", str(tmp_path / "restart.db"))
    runs = []
    release = asyncio.Event()

    class PausingHarness:
        def __init__(self, root):
            pass

        async def run(self, query, **kw):
            runs.append((query, kw["resume"], kw["session_id"]))
            await release.wait()
            return {
                "status": "paused" if len(runs) == 1 else "done",
                "final_answer": "receipt",
                "mode": "coding:verify",
                "plan": [],
                "changed": [],
                "checks_passed": [],
                "delegates": 0,
                "tools_used": [],
            }

    monkeypatch.setattr(harness, "CodingHarness", PausingHarness)

    async def scenario():
        owner = {"user_id": "probe", "thread_id": "recovery"}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://localhost"
        ) as client:

            async def begin(text):
                value = await client.post(
                    "/chat",
                    json={
                        **owner,
                        "task_mode": "coding",
                        "query": text,
                        "workspace": str(tmp_path),
                    },
                )
                return value.json()["run_id"]

            first = await begin("Build")
            resp = await client.post(
                f"/run/{first}/message",
                json={**owner, "message": "Следующая задача: Test"},
            )
            assert resp.is_success
            release.set()
            await server._RUNS[first]["task"]
            assert "next_run" not in server._RUNS[first]
            server._RUNS.clear()
            state = await begin("покажи очередь")
            assert "Test" in server._RUNS[state]["result"]["answer"] and len(runs) == 1
            second = await begin("продолжи очередь")
            await server._RUNS[second]["task"]
            await server._RUNS[server._RUNS[second]["next_run"]]["task"]
            assert [(q, r) for q, r, _ in runs] == [
                ("Build", False),
                ("Build", True),
                ("Test", False),
            ]
            assert runs[0][2] == runs[1][2] != runs[2][2]

    asyncio.run(scenario())


def test_recover_before_and_after_queue_claim(lane):
    jobs, req = lane
    jobs.edit([("enqueue", "", "Second task")])
    jobs.finish(True)
    restored = Jobs("one", req)
    req.query = "продолжи очередь"
    restored.begin(req)
    assert not req.resume and req.query == "Second task"
    with pytest.raises(ValueError):
        jobs.claim()
    restored.claim()
    later = Jobs("one", req)
    req.query = "продолжи очередь"
    later.begin(req)
    assert req.resume and later.session == restored.session
