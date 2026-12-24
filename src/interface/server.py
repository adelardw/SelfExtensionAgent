"""
FastAPI-сервер: единый вход для всех клиентов (ПК, телефон, Telegram).

Запуск:  python -m src.server   (бэкенд на 127.0.0.1:8000 — loopback по умолчанию)
         LAN-доступ (телефон на том же Wi-Fi) — ОСОЗНАННО: AGENT_BIND_HOST=0.0.0.0
         (нужны AGENT_API_TOKEN, AGENT_ALLOWED_HOSTS и TLS).

Эндпоинты:
  POST /chat            — основной диалог с агентом
  GET  /diagnose        — самодиагностика (трейсы + деградация)
  GET  /memory/facts    — что агент знает о пользователе (персонализация)
  GET  /memory/goal     — активная стоящая цель + rubric
  GET  /traces          — статистика по нодам графа
"""
from __future__ import annotations

from src.config.config_paths import load_base_config

import asyncio
import os
from typing import Literal
import sqlite3
import time
from pathlib import Path

import contextvars
import tempfile
import uuid

from langchain_core.callbacks import BaseCallbackHandler

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from omegaconf import OmegaConf
from pydantic import BaseModel

from src.browser import browser_bridge
from src.interface import chat_store, clarify
from src.config import cli_config
from src.runtime import hitl, runbudget, run_context
from src.data import knowledge_base
from src.llm import llm, usage
from src import media
from src.graph.agent import build_graph, memory_store, rebuild_llms
from src.improve import graph_backward
from src.tracing import diagnose, trace_store
from src.tools import skill_health, skill_repair

app = FastAPI(title="Self-Extension Agent", version="0.2.0")
from src.security.http import AgentHTTPGuard, validate_bind
app.add_middleware(AgentHTTPGuard)

# GUI — собранный React/Vite-фронт (frontend/dist). Тонкий клиент + мозг: сервер отдаёт
# статику, она говорит с /chat. Собрать: `cd frontend && npm install && npm run build`.
_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"  # interface→src→root
if (_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")


@app.get("/", response_class=HTMLResponse)
def webui():
    """Веб-GUI на http://localhost:8000/ (или нативное окно desktop.py)."""
    idx = _DIST / "index.html"
    if idx.exists():
        return FileResponse(idx)
    return HTMLResponse(
        "<h1>self-extension</h1><p>GUI не собран. Выполни: "
        "<code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code></p>", status_code=404)
_cfg = load_base_config()
_last_request = time.time()
_idle_done = False  # чтобы не гонять improve повторно за один idle-период
_graph = None       # строится на старте с АСИНХРОННЫМ чекпойнтером


@app.on_event("startup")
async def _build_graph_async() -> None:
    """Граф — с АСИНХРОННЫМ SqliteSaver: /chat зовёт `await ainvoke`, а синхронный
    SqliteSaver async-методы не поддерживает (был источник 500). Фолбэк — MemorySaver
    (состояние графа не персистится, но история тредов всё равно живёт в chat_store)."""
    global _graph
    validate_bind(os.getenv('AGENT_BIND_HOST', '127.0.0.1'))
    from src.security.integrity import require_integrity
    require_integrity()
    # GUI: пользователь — локальный оператор, рядом. Без auto-accept side-effect тулы
    # уходят в deny-by-default (нет канала подтверждения в окне) → агент «ждёт
    # подтверждения», которое не появляется. auto-accept → браузер/плеер реально работают.
    # (Коммерцию/покупки агент всё равно отказывается делать на уровне логики.)
    hitl.set_work_mode(cli_config.get_cli("work_mode") or "auto-accept")
    # SearXNG: в .app cwd=support-каталог → .env не грузится → SEARXNG_URL пуст. Берём из
    # GUI-конфига (задаётся в Настройках) и кладём в окружение, чтобы веб/image-поиск его видел.
    _sx = cli_config.get_cli("searxng_url")
    if _sx:
        import os as _o
        _o.environ["SEARXNG_URL"] = _sx
    # Модальности текущей модели (image/audio/…) — узнаём у OpenRouter раз на старте, кэшируем (фон,
    # не блокируем старт): чтобы картинка шла напрямую без пере-сохранения настроек.
    asyncio.create_task(asyncio.to_thread(llm.remember_modalities))
    # Интерактивные каналы: уточнения (Q/A мультиселект) и подтверждения surface в GUI.
    clarify.set_clarifier(_server_clarifier)
    hitl.set_confirmer(_server_confirmer)
    Path("data").mkdir(parents=True, exist_ok=True)
    try:
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        conn = await aiosqlite.connect("data/checkpoints.db")
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        _graph = build_graph(saver)
    except Exception as e:  # noqa: BLE001
        from langgraph.checkpoint.memory import MemorySaver

        print(f"[server] AsyncSqliteSaver недоступен ({type(e).__name__}: {e}) → MemorySaver")
        _graph = build_graph(MemorySaver())

    # Мост браузерного расширения — поднимаем СРАЗУ при старте, чтобы расширение могло
    # подключиться (агент в ТВОЁМ Chrome). Идемпотентно. Печатаем токен для попапа.
    try:
        browser_bridge.ensure_server()

        async def _ext_chat(text: str) -> str:
            """Чат ИЗ попапа расширения → тот же граф, тред 'extension'."""
            try:
                hist = chat_store.get_messages("extension", last=_HISTORY_LIMIT)
                with run_context.request_scope(f"ext-{uuid.uuid4().hex}", "local"):  # изоляция per-request
                    r = await _graph.ainvoke(
                        {"query": text, "user_id": "local", "session_id": "extension",
                         "interactive": True,  # desktop/extension: доводим без «продолжи»
                         "chat_history": hist + [{"role": "user", "content": text}]},
                        config={"configurable": {"thread_id": "extension"}, "recursion_limit": 50})
                ans = r.get("final_answer", "") or "(пустой ответ)"
                chat_store.record_turn("extension", "local", text, ans)
                return ans
            except Exception as ex:  # noqa: BLE001
                return f"ошибка: {type(ex).__name__}: {ex}"

        browser_bridge.set_chat_handler(_ext_chat)
        print(f"[server] 🧩 мост браузера слушает 127.0.0.1:{browser_bridge.PORT}; токен доступен в локальных настройках")
    except Exception as e:  # noqa: BLE001
        print(f"[server] мост браузера не поднялся: {type(e).__name__}: {e}")


# Рабочий буфер связности реплик: последние N сообщений треда (берём из
# персистентного chat_store, поверх долгой памяти). Долгая память остаётся опорой.
_HISTORY_LIMIT = 20
_THREAD_FILES: dict[str, list[str]] = {}  # thread_id → приложенные файлы (сессионные вложения)

# ── Интерактивные прогоны: уточнения (Q/A с мультиселектом) и подтверждения по HTTP ──
# Прогон идёт фоновой задачей; когда граф зовёт clarify/confirm — кладём «pending» в реестр
# и ЖДЁМ Future. Клиент поллит /run/{id}, рендерит Q/A, шлёт ответ в /run/{id}/respond.
_RUNS: dict[str, dict] = {}
_cur_run: contextvars.ContextVar[str] = contextvars.ContextVar("server_run", default="")


async def _await_user(kind: str, payload: dict, timeout: float = 0.0):
    """Выставить pending текущему прогону и ЖДАТЬ ответ клиента СКОЛЬКО УГОДНО ДОЛГО.

    timeout=0 (дефолт) → без таймаута: вопрос висит, пока человек не ответит (фишка HITL —
    как AskUserQuestion в Claude Code). Раньше стоял 900с, после чего вопрос молча
    подменялся допущением — пользователь возвращался к уже «решённой» за него задаче.
    Часы прогона на это время стоят (runbudget.human_pause в clarify/hitl)."""
    run = _RUNS.get(_cur_run.get())
    if not run:
        return None
    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    run["pending"] = {"type": kind, **payload}
    run["future"] = fut
    run["status"] = "waiting"
    try:
        ans = await (asyncio.wait_for(fut, timeout=timeout) if timeout > 0 else fut)
    except Exception:  # noqa: BLE001 — отмена прогона/дисконнект → допущение
        ans = None
    run["pending"] = None
    run["future"] = None
    run["status"] = "running"
    return ans


async def _server_clarifier(items: list[dict]):
    """Канал уточнений: показать вопросы (с вариантами) в GUI, вернуть ответы."""
    qs = [{"question": it.get("question", ""), "options": list(it.get("options", []) or []),
           "why": it.get("why", "")} for it in items]
    return await _await_user("clarify", {"questions": qs})  # list[str] | None


async def _server_confirmer(description: str):
    """Канал подтверждений (активен в режиме manual; в auto-accept не зовётся)."""
    ans = await _await_user("confirm", {"text": description})
    return ans if ans is not None else False


class ChatIn(BaseModel):
    user_id: str
    query: str
    thread_id: str | None = None  # тред-разговор (GUI); по умолчанию = user_id (обратная совместимость)
    task_mode: Literal["general", "coding"] = "general"
    reasoning: Literal["auto", "low", "medium", "high"] = "auto"
    execution: Literal["auto", "plan"] = "auto"
    workspace: str = ""
    resume: bool = False


class SettingsIn(BaseModel):
    provider: str | None = None      # "openrouter" | "ollama"
    model: str | None = None         # основная (fast) модель
    code_model: str | None = None    # модель для кода/исполнения
    deep_model: str | None = None    # модель для тяжёлого ревью
    base_url: str | None = None
    api_key: str | None = None
    work_mode: str | None = None     # "manual" | "auto-accept" | "auto"
    force_mode: str | None = None    # "" (авто) | fast | reason | act | deliberate | heavy
    searxng_url: str | None = None   # свой SearXNG для веб/image-поиска (напр. http://localhost:8080)


@app.on_event("startup")
async def _start_idle_loop() -> None:
    """Idle-триггер само-улучшения: после N секунд без запросов запускает graph_backward."""
    imp = _cfg.get("improve", {})

    async def loop():
        global _idle_done
        while True:
            await asyncio.sleep(60)
            idle = time.time() - _last_request
            if imp.get("auto", False) and idle >= imp.get("idle_seconds", 900) and not _idle_done:
                _idle_done = True
                try:
                    res = await asyncio.to_thread(graph_backward, memory_store, imp.get("min_failures", 3))
                    print(f"[idle self-improve] {res}")
                except Exception as e:  # noqa: BLE001
                    print(f"[idle self-improve] failed: {e}")

    asyncio.create_task(loop())


class RespondIn(BaseModel):
    answers: list[str] | None = None   # ответы на clarify-вопросы (по порядку)
    value: str | None = None           # ответ на confirm


# Узлы графа → понятные шаги для GUI (видимый ход исполнения).
_PROGRESS = {
    "recall": "Recalling context", "goal": "Setting the goal", "reflexion": "Choosing the approach",
    "act": "Acting", "reason": "Reasoning", "fast_answer": "Answering", "clarify_gate": "Clarifying",
    "router": "Routing", "create_skills": "Creating a skill", "sgr_create": "Validating the skill",
    "skill_selector": "Selecting skills", "capability_research": "Finding capability / MCP",
    "decompose": "Breaking into steps", "skill_injection": "Wiring up tools",
    "step_executor": "Executing a step", "synthesize": "Assembling the answer", "review": "Deep review",
    "validation": "Validating", "reflect": "Remembering",
}


class _TraceCb(BaseCallbackHandler):
    """Лёгкий трейс для интерпретируемости в UI: ТУЛЫ, которые агент реально звал, по порядку
    (включая MCP-тулы), с РАНТАЙМОМ каждого (on_tool_end − on_tool_start) — видно, что внутри шага
    ело время (search_web / browse / LLM-раунды). Узлы графа идут отдельно (run['steps'])."""

    def __init__(self) -> None:
        self.tools: list[dict] = []        # [{"name": str, "sec": float|None}] по порядку вызова
        self._starts: dict[str, tuple] = {}  # run_id → (idx, monotonic-старт)

    def on_tool_start(self, serialized, input_str=None, *, run_id=None, **kwargs) -> None:  # noqa: ANN001, ARG002
        name = (serialized or {}).get("name") if isinstance(serialized, dict) else ""
        name = name or kwargs.get("name") or "tool"
        self.tools.append({"name": name, "sec": None})
        if run_id is not None:
            self._starts[str(run_id)] = (len(self.tools) - 1, time.monotonic())

    def on_tool_end(self, output, *, run_id=None, **kwargs) -> None:  # noqa: ANN001, ARG002
        st = self._starts.pop(str(run_id), None)
        if st:
            idx, t0 = st
            if 0 <= idx < len(self.tools):
                self.tools[idx]["sec"] = round(time.monotonic() - t0, 1)


async def _heal_bg() -> None:
    """Фоновая самопочинка деградировавших навыков после прогона (best-effort, не трогает ответ)."""
    try:
        res = await skill_repair.heal_degraded()
        for r in res:
            print(f"[self-heal] {r.get('skill')}: {'✓' if r.get('ok') else '✗'} {r.get('reason')}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[self-heal] фон упал: {type(e).__name__}: {e}", flush=True)


_CODING_LOCKS: dict[str, asyncio.Lock] = {}


def _append_chat(run, *rows):
    chat_store.record_messages(run['thread_id'], run['user_id'], list(rows))
    run['messages'].extend({'role': role, 'content': content} for role, content in rows)


def _active_coding(tid, uid):
    return next((key for key, run in _RUNS.items()
                 if run.get('thread_id') == tid and run.get('user_id') == uid
                 and run.get('task_mode') == 'coding' and run['status'] in {'running', 'waiting'}), None)


async def _run_coding(run_id: str, inp: ChatIn, tid: str) -> None:
    from src.coding.harness import CodingHarness
    run = _RUNS[run_id]
    from src.coding.control import SessionControl
    control = run.setdefault('control', SessionControl())
    try:
        root = Path(inp.workspace or os.getenv("AGENT_PROJECT_ROOT") or Path.cwd()).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("workspace must be a directory")
        lock = _CODING_LOCKS.setdefault(str(root), asyncio.Lock())

        def progress(event):
            run["progress"] = event["message"]
            run["mode"] = "coding:" + event["phase"]
            run["tokens"] = event.get("usage", {}).get("tokens", 0)
            if event["phase"] not in run["steps"]:
                run["steps"].append(event["phase"])
            run.setdefault("research_log", []).append(event["message"])
            del run["research_log"][:-80]

        run["progress"] = "Waiting for workspace"
        # All writes to one workspace are serialized, including different chat threads.
        async with lock:
            if run.get("jobs"):
                run["jobs"].claim()
            with run_context.request_scope("coding-" + run_id, inp.user_id):
                result = await CodingHarness(root).run(inp.query, reasoning=inp.reasoning,
                    execution=inp.execution, session_id=run["jobs"].session if run.get("jobs") else inp.user_id + ":" + tid,
                    resume=inp.resume, progress=progress, control=control)
        answer = result["final_answer"]
        if result.get("completion", {}).get("disputed"):
            answer += '\n\nНезависимая проверка не подтвердила результат. Успех не записан в память.'
        if control.steering_failures or control.pending:
            answer += '\n\nЧасть уточнений не была обработана до завершения работы.'
        if 'messages' in run:
            _append_chat(run, ('assistant', answer))
        else:
            chat_store.record_turn(tid, inp.user_id, inp.query, answer)
        run["result"] = {"answer": answer, "thread_id": tid, "mode": result["mode"],
                         "coding_status": result["status"], "plan": result["plan"],
                         "completion": result.get("completion", {}),
                         "warnings": result.get("warnings", []),
                         "changed": result["changed"], "checks_passed": result["checks_passed"],
                         "delegates": result["delegates"], "tools_used": [{"name": n, "sec": None} for n in result["tools_used"]],
                         "tokens": result.get("tokens", 0), "tokens_in": result.get("tokens_in", 0),
                         "tokens_out": result.get("tokens_out", 0), "cost": result.get('cost', 0),
                         "title": (chat_store.get_thread(tid) or {}).get("title", ""),
                         "research_log": run.get("research_log", [])}
        run['result'].update(context=result.get('context', {}), supervisor=result.get('supervisor', {}))
        run["status"] = "done"
    except asyncio.CancelledError:
        run["status"], run["error"] = "error", "Stopped; checkpoint retained. Use resume to continue."
    except Exception as exc:
        run["status"], run["error"] = "error", f"{type(exc).__name__}: {exc}"

    finally:
        if 'messages' in run:
            control.chat.closed = True
            if run['status'] == 'error':
                _append_chat(run, ('assistant', 'Выполнение прервано.'))
            jobs = run.get("jobs")
            if jobs:
                success = ((run.get("result") or {}).get("coding_status") in {"done", "planned"}
                           and not run["result"].get("completion", {}).get("disputed")
                           and not control.pause and not control.pending and not control.steering_failures
                           and not control.chat.choice and not control.chat.unresolved)
                try:
                    following = jobs.finish(success)
                    if following:
                        follow = inp.model_copy(update={"query": following["text"], "resume": False})
                        run["next_run"] = _start_run(follow, tid, queued=True, jobs=jobs)["run_id"]
                    elif not success:
                        _append_chat(run, ("assistant", "Очередь остановлена. Для восстановления из контрольной точки напишите «продолжи очередь», для сброса — «отмени очередь»."))
                except ValueError:
                    _append_chat(run, ("assistant", "Очередь изменилась. Автозапуск остановлен."))


class ThreadMessage(BaseModel, extra='forbid'):
    thread_id: str
    user_id: str
    message: str


@app.post('/run/{run_id}/message')
async def thread_message(run_id: str, inp: ThreadMessage) -> dict:
    run = _RUNS.get(run_id)
    if not run or run.get('thread_id') != inp.thread_id or run.get('user_id') != inp.user_id:
        raise HTTPException(404, 'unknown thread or run')
    if run['status'] != 'running' or 'messages' not in run or run['control'].chat.closed:
        raise HTTPException(409, 'Задача завершилась или ожидает ответа на вопрос.')
    text = inp.message.strip()
    if not 1 <= len(text) <= 8000:
        raise HTTPException(422, 'Введите от 1 до 8000 символов.')
    try:
        control = run['control']
        answer = control.chat.receive(control, text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    _append_chat(run, ('user',text), ('assistant',answer))
    return {'answer':answer}


async def _run_graph(run_id: str, inp: ChatIn, tid: str) -> None:
    """Фоновый прогон через astream: прогресс по узлам → run['progress'], а clarify/confirm
    всплывают в _RUNS[run_id] и ждут клиента."""
    _cur_run.set(run_id)
    if inp.task_mode == "coding":
        await _run_coding(run_id, inp, tid)
        return
    run = _RUNS[run_id]
    try:
        query = inp.query
        files = _THREAD_FILES.get(tid)
        # САНИТАЙЗ: add_session_file при несуществующем src возвращает СТРОКУ "[файл не найден: …]",
        # которая попадала в _THREAD_FILES как «путь» → потом «не найден» + конфабуляция. Отсекаем
        # такие записи и реально несуществующие пути ДО обработки.
        if files:
            files = [f for f in files if not str(f).startswith("[") and Path(f).exists()]
        # Диагностика в трейс: что РЕАЛЬНО дошло (имена + существование) — чтобы не гадать.
        run["attach"] = [{"n": Path(f).name, "ok": Path(f).exists()}
                         for f in (_THREAD_FILES.get(tid) or [])]
        image_paths: list = []
        if files:
            _att_t0 = time.monotonic()  # «Reading attachments» — РЕАЛЬНЫЙ шаг в трейсе (с таймингом)
            run["progress"] = "Reading attachments"
            if "Reading attachments" not in run["steps"]:
                run["steps"].append("Reading attachments")
            imgs = [f for f in files if Path(f).suffix.lower() in media.IMAGE_EXTS]
            run["n_attached"], run["n_images"] = len(files), len(imgs)  # для трейса: дошло ли вложение
            # vision_supported при непрогретом кэше делает сетевой фетч (urlopen 8с) → в поток, чтобы
            # НЕ морозить event loop сервера (после первого раза — мгновенно из кэша).
            direct = bool(imgs) and await asyncio.to_thread(llm.vision_supported)
            image_paths = imgs if direct else []
            # direct (мультимодальная модель) → fast/reason читают картинку САМИ (image_url), описывать
            # её НЕ надо (это были лишние ~10с/картинку vision-вызовов на «Reading attachments»).
            # НЕ direct (text-only) → описываем в текст (единственный способ её «прочитать»).
            others = [f for f in files if f not in imgs] if direct else list(files)
            if image_paths:  # пометка для reflexion/decompose (они видят только текст)
                query = f"{query}\n\n[К сообщению приложено изображений: {len(image_paths)} — посмотри на них.]"
            if others:
                try:
                    ctx = await media.attachment_context_async(others, inp.query)
                    if ctx:
                        query = f"{query}\n\n=== ПРИЛОЖЕННЫЕ ФАЙЛЫ ===\n{ctx}"
                except Exception as e:  # noqa: BLE001
                    print(f"[chat] attachment_context failed: {e}")
            run.setdefault("timings", {})["Reading attachments"] = round(time.monotonic() - _att_t0, 1)
        history = chat_store.get_messages(tid, last=_HISTORY_LIMIT)
        state: dict = {}
        _scope_id = f"chat-{uuid.uuid4().hex}"
        with run_context.request_scope(_scope_id, inp.user_id):  # изоляция per-request
            tracker = usage.TokenTracker()  # ловит usage каждого LLM-вызова прогона (в десктопе их не было)
            trace_cb = _TraceCb()           # трейс тулов для интерпретируемости в UI
            _last_ts = time.monotonic()     # для тайминга по нодам (где реально уходит время)
            async for chunk in _graph.astream(
                {"query": query, "user_id": inp.user_id, "session_id": tid,
                 "force_mode": cli_config.get_cli("force_mode") or "",
                 "image_paths": image_paths,  # картинки — напрямую в мультимодальную модель
                 "has_attachments": bool(files),  # свежие вложения → recall не подменяет их findings'ами
                 "interactive": True,  # desktop: доводим план без «продолжи» (план самоограничен)
                 "chat_history": history + [{"role": "user", "content": inp.query}]},
                config={"configurable": {"thread_id": tid}, "recursion_limit": 50,
                        "callbacks": [tracker, trace_cb]},
                stream_mode="updates",
            ):
                for node, delta in (chunk or {}).items():
                    _now = time.monotonic()
                    lbl = _PROGRESS.get(node, node)
                    # длительность ноды ≈ время между апдейтами (update приходит, когда нода завершилась).
                    # Накапливаем по метке (шаги executor повторяются) → видно, ЧТО ел время.
                    run.setdefault("timings", {})[lbl] = round(
                        run.get("timings", {}).get(lbl, 0.0) + (_now - _last_ts), 1)
                    _last_ts = _now
                    run["progress"] = lbl
                    if lbl not in run["steps"]:
                        run["steps"].append(lbl)
                    if isinstance(delta, dict):
                        state.update(delta)
                    run["tokens"] = tracker.total       # живой счётчик на лету (для поллинга)
                    run["tools_used"] = list(trace_cb.tools)            # трейс: какие тулы звал
                    run["mode"] = state.get("mode", "") or run.get("mode", "")
                    run["rationale"] = state.get("mode_rationale", "") or run.get("rationale", "")
                    run["findings_used"] = bool(state.get("findings_used"))  # сработал ли кэш находок
                    rlog = run_context.research_log()  # шаги дисциплинированного research (intra-node)
                    if rlog:
                        run["research_log"] = rlog
                    arts = run_context.artifacts()  # файлы, произведённые агентом для отдачи
                    if arts:  # наружу — без серверного path (утечка ФС), только id/name/nrows/kind
                        run["artifacts"] = [{k: a.get(k) for k in ("id", "name", "nrows", "kind")} for a in arts]
        answer = state.get("final_answer", "")
        chat_store.record_turn(tid, inp.user_id, inp.query, answer)
        t = chat_store.get_thread(tid)
        run["result"] = {"answer": answer, "thread_id": tid, "title": (t or {}).get("title", ""),
                         "mode": state.get("mode", ""), "active_tools": state.get("active_tools", []),
                         "tools_used": list(trace_cb.tools), "rationale": state.get("mode_rationale", ""),
                         "findings_used": bool(state.get("findings_used")), "timings": dict(run.get("timings", {})),
                         "research_log": run.get("research_log", []),
                         "artifacts": run.get("artifacts", []),
                         "n_attached": run.get("n_attached", 0), "n_images": run.get("n_images", 0),
                         "attach": run.get("attach", []),
                         "tokens": tracker.total, "tokens_in": tracker.input, "tokens_out": tracker.output,
                         "cost": round(tracker.cost(), 4), "cached_rate": round(tracker.cache_hit_rate, 2)}
        run["status"] = "done"
        # САМОПОЧИНКА навыков В ФОНЕ (не в графе → нет user-latency): если за прогон навык
        # деградировал (серия сбоев одного класса), чиним после ответа. Loop сервера живёт → задача
        # доработает. Ошибки самопочинки не трогают ответ (фон, best-effort).
        if skill_health.degraded():
            asyncio.create_task(_heal_bg())
    except asyncio.CancelledError:
        run["error"], run["status"] = "Stopped by operator", "error"
        raise
    except Exception as e:  # noqa: BLE001
        run["error"] = f"{type(e).__name__}: {e}"
        run["status"] = "error"
    finally:
        # Вложения — ПЕР-СООБЩЕНИЕ: чистим после прогона, иначе _THREAD_FILES копит ВСЕ картинки треда
        # → следующий запрос обрабатывает старые (часть удалена → «не считаны») и агент конфабулирует
        # из findings. UI и так гасит чипы при отправке — синхронизируем бэкенд. (clarify — внутри astream,
        # сюда доходим только по завершении всего прогона.)
        _THREAD_FILES.pop(tid, None)


@app.post("/chat")
async def chat(inp: ChatIn) -> dict:
    """Старт прогона. Возвращает run_id; клиент поллит /run/{run_id}."""
    global _last_request, _idle_done
    _last_request = time.time()
    _idle_done = False
    tid = inp.thread_id or inp.user_id
    thread = chat_store.get_thread(tid)
    if thread and thread.get("user_id") != inp.user_id:
        raise HTTPException(404, "unknown thread")
    if inp.task_mode == 'coding':
        from src.security.sensitive import guard_text
        try:
            guard_text(inp.query)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    if _active_coding(tid, inp.user_id):
        raise HTTPException(409, 'В этом диалоге уже есть активная задача.')
    return _start_run(inp, tid)


def _start_run(inp, tid, *, queued=False, jobs=None):
    original = inp.query
    notice = None
    if inp.task_mode == "coding" and not queued:
        from src.interface.thread_jobs import Jobs
        try:
            jobs = Jobs(tid, inp)
            notice = jobs.begin(inp)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    run_id = uuid.uuid4().hex
    _RUNS[run_id] = {"status": "running", "pending": None, "future": None, "result": None,
                     "error": None, "progress": "Starting", "steps": [], 'task_mode': inp.task_mode}
    if inp.task_mode == 'coding':
        from src.coding.control import SessionControl
        from src.coding.thread_chat import ThreadChat
        control = SessionControl()
        run = _RUNS[run_id]
        run.update(control=control, jobs=jobs, messages=[], user_id=inp.user_id, thread_id=tid)
        control.chat = ThreadChat(lambda text: _append_chat(run, ('assistant', text)), jobs=jobs)
        if not queued:
            _append_chat(run, ('user', original))
            if notice:
                _append_chat(run, ("assistant", notice))
                control.chat.closed = True
                run.update(status="done", result={"answer": notice, "thread_id": tid, "mode": "coding:queue"})
        else:
            _append_chat(run, ('assistant', 'Начинаю следующую задачу.'))
    if len(_RUNS) > 60:  # анти-утечка: чистим старые завершённые
        for k in [k for k, v in list(_RUNS.items()) if v["status"] in ("done", "error")][:40]:
            _RUNS.pop(k, None)
    if not notice:
        _RUNS[run_id]["task"] = asyncio.create_task(_run_graph(run_id, inp, tid))
    return {"run_id": run_id}


@app.get("/run/{run_id}")
async def live_status(run_id: str, since: int = 0) -> dict:
    state = run_status(run_id)
    run = _RUNS.get(run_id)
    if run and 'messages' in run:
        state.update(messages=run['messages'][max(0,since):], cursor=len(run['messages']),
                     next_run=run.get('next_run'))
    return state


def run_status(run_id: str) -> dict:
    """Статус прогона: running | waiting(+pending Q/A) | done(+answer) | error."""
    run = _RUNS.get(run_id)
    if not run:
        return {"status": "unknown"}
    st = run["status"]
    _trace = {"tokens": run.get("tokens", 0), "tools_used": run.get("tools_used", []),
              "mode": run.get("mode", ""), "rationale": run.get("rationale", ""),
              "findings_used": run.get("findings_used", False), "timings": run.get("timings", {}),
              "research_log": run.get("research_log", []),
              "artifacts": run.get("artifacts", []),
              "n_attached": run.get("n_attached", 0), "n_images": run.get("n_images", 0),
              "attach": run.get("attach", [])}
    if st == "waiting":
        return {"status": "waiting", "pending": run["pending"], "progress": run["progress"],
                "steps": run["steps"], **_trace}
    if st == "done":
        return {"status": "done", **(run["result"] or {}), "steps": run["steps"]}
    if st == "error":
        return {"status": "error", "error": run["error"], "steps": run["steps"]}
    return {"status": "running", "progress": run["progress"], "steps": run["steps"], **_trace}


@app.post("/run/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict:
    run = _RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="unknown run")
    task = run.get("task")
    if task and not task.done():
        if 'messages' in run:
            run['control'].chat.closed = True
            run.update(status='error', error='Остановлено.')
        task.cancel()
    return {"cancelled": True}


class SteerIn(BaseModel):
    message: str = ''
    interrupt: bool = True
    target: str = 'main'
    action: Literal['steer', 'pause', 'switch'] = 'steer'
    mode: str | None = None
    profile: dict | None = None


@app.post('/run/{run_id}/steer')
async def steer_run(run_id: str, inp: SteerIn) -> dict:
    run = _RUNS.get(run_id)
    if not run or run.get('status') not in {'running', 'waiting'}:
        raise HTTPException(409, 'run is not active')
    control = run.get('control')
    if control is None:
        raise HTTPException(400, 'live steering is available for coding runs')
    supervisor = getattr(control, 'supervisor', None)
    if inp.target != 'main' and (supervisor is None or inp.target not in supervisor.agents):
        raise HTTPException(404, 'unknown subagent')
    if inp.target != 'main' and supervisor.agents[inp.target]['status'] in {'done','paused','interrupted','partial','error'}:
        raise HTTPException(409, 'subagent has finished; steer the parent to schedule new work')
    if inp.action == 'switch':
        scheduler = getattr(control, 'scheduler', None)
        if scheduler is None or inp.mode is None or inp.target not in scheduler.nodes:
            raise HTTPException(422, 'mode switching requires cognitive orchestration and a mode')
        try:
            if inp.profile:
                inp.mode=scheduler.profiles.install(inp.profile,scheduler.nodes[inp.target].ceiling)
            scheduler.switch(inp.target, inp.mode)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {'accepted':True, 'mode':inp.mode, 'target':inp.target, 'context_preserved':True}
    if inp.action == 'pause':
        if inp.target == 'main': control.pause = True
        else: control.cancelled_agents.add(inp.target)
    try:
        return control.post(inp.message, inp.interrupt, inp.target)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get('/run/{run_id}/context')
def coding_context(run_id: str) -> dict:
    run = _RUNS.get(run_id)
    if not run or not run.get('control'):
        raise HTTPException(404, 'coding run not found')
    control = run['control']
    supervisor = getattr(control, 'supervisor', None)
    return {**control.snapshot, 'thinking': control.thinking, 'steering': control.history,
            'cognition': control.scheduler.report() if hasattr(control, 'scheduler') else [],
            'profiles': control.scheduler.profiles.inventory() if hasattr(control,'scheduler') else [],
            'proposals': [control.orchestrator.branches.view(p) for p in control.orchestrator.branches.proposals.values()] if hasattr(control,'orchestrator') else [],
            'supervisor': supervisor.view(include_context=True) if supervisor else {}}


@app.get("/artifact/{artifact_id}")
def get_artifact(artifact_id: str):
    """Отдать произведённый агентом файл (xlsx/csv) на скачивание. id жёстко валидируется внутри
    resolve_artifact (только hex, путь строго в artifacts/<id>/ → анти-traversal)."""
    from src.runtime.artifacts import resolve_artifact
    from fastapi import HTTPException
    p = resolve_artifact(artifact_id)
    if not p or not p.exists():
        raise HTTPException(status_code=404, detail="artifact not found")
    return FileResponse(str(p), filename=p.name, media_type="application/octet-stream")


@app.post("/run/{run_id}/respond")
async def run_respond(run_id: str, r: RespondIn) -> dict:
    """Ответ пользователя на pending уточнение/подтверждение → продолжить прогон."""
    run = _RUNS.get(run_id)
    fut = run and run.get("future")
    if not fut or fut.done():
        return {"ok": False}
    if (run["pending"] or {}).get("type") == "clarify":
        if 'messages' in run:
            for question, answer in zip(run['pending']['questions'], r.answers or []):
                _append_chat(run, ('assistant',question['question']), ('user',answer))
        fut.set_result(r.answers or [])
    else:
        if not r.value:
            raise HTTPException(422, 'Требуется явный ответ на подтверждение.')
        fut.set_result(r.value)
    return {"ok": True}


@app.get("/chats")
def chats(user_id: str = "local", limit: int = 50) -> list[dict]:
    """Список тредов-разговоров (избранные первыми, затем по свежести) — боковая панель GUI."""
    return chat_store.list_threads(user_id, limit=limit)


@app.get("/chats/{thread_id}")
async def chat_messages(thread_id: str, user_id: str = "local") -> dict:
    """Сообщения одного треда + его метаданные (для открытия разговора в GUI)."""
    thread = chat_store.get_thread(thread_id)
    if thread and thread.get("user_id") != user_id:
        raise HTTPException(404, "unknown thread")
    active = _active_coding(thread_id, user_id)
    return {"thread": thread, "active_run":active,
            "cursor": len(_RUNS[active]['messages']) if active else 0,
            "messages": chat_store.get_messages(thread_id)}


@app.post("/chats/{thread_id}/favorite")
def chat_favorite(thread_id: str) -> dict:
    """Переключить ★ у треда; возвращает новое состояние."""
    return {"favorite": chat_store.toggle_favorite(thread_id)}


@app.delete("/chats/{thread_id}")
def chat_delete(thread_id: str) -> dict:
    chat_store.delete_thread(thread_id)
    return {"deleted": True}


@app.post("/upload")
async def upload(thread_id: str, file: UploadFile = File(...)) -> dict:
    """Приложить документ/файл к треду (pdf/doc/image/audio/…) — мультимодальное вложение."""
    from src.security.attachments import MAX_BYTES
    from src.security.sensitive import SecurityViolation
    from fastapi import HTTPException
    name = Path(file.filename or 'file').name
    if name in {'.', '..', ''}: raise HTTPException(400, 'Invalid attachment name')
    with tempfile.TemporaryDirectory(prefix='sea-upload-') as folder:
        tmp = Path(folder)/name
        with tmp.open('xb') as out:
            tmp.chmod(0o600)
            size = 0
            while chunk := await file.read(1024**2):
                size += len(chunk)
                if size > MAX_BYTES: raise HTTPException(413, 'Attachment size limit exceeded')
                out.write(chunk)
        try:
            stored = await asyncio.to_thread(knowledge_base.add_session_file, thread_id, str(tmp))
        except SecurityViolation as exc:
            raise HTTPException(400, str(exc)) from None
        except Exception:
            raise HTTPException(400, 'Attachment could not be admitted') from None
    lst = _THREAD_FILES.setdefault(thread_id, [])
    if stored not in lst:
        lst.append(stored)
    return {"name": file.filename, "count": len(_THREAD_FILES[thread_id]),
            "vision_warn": await _vision_warn([file.filename or ""])}


class AttachLocalIn(BaseModel):
    thread_id: str
    paths: list[str]


@app.post("/attach_local")
async def attach_local(inp: AttachLocalIn) -> dict:
    """Десктоп (pywebview): нативный файл-диалог отдаёт ЛОКАЛЬНЫЕ пути, а сервер на той же машине —
    читает их сам (без заливки контента по HTTP). В WKWebView программный клик по <input type=file>
    не открывает панель → фронт зовёт pywebview.api.pick_files() и шлёт пути сюда."""
    names: list[str] = []
    errors: list[str] = []
    for p in inp.paths:
        try:
            stored = await asyncio.to_thread(knowledge_base.add_session_file, inp.thread_id, p)
            lst = _THREAD_FILES.setdefault(inp.thread_id, [])
            if stored not in lst:  # дедуп: не плодим дубли (был баг «5 вместо 3»)
                lst.append(stored)
            names.append(Path(p).name)
        except BaseException as e:  # noqa: BLE001 — pyo3-панику парсеров тоже ловим, не 500
            errors.append(f"{Path(p).name}: {type(e).__name__}")
    return {"names": names, "errors": errors, "count": len(_THREAD_FILES.get(inp.thread_id, [])),
            "vision_warn": await _vision_warn(inp.paths)}


async def _vision_warn(names: list) -> bool:
    """Среди вложений есть картинка, а текущая модель её НЕ читает (text-only)? Тогда предупреждаем
    юзера выбрать мультимодальную модель — описать картинку всё равно нечем (vision идёт через ту же
    модель). vision_supported читает кэш модальностей (фетч раз на модель) → в поток, не морозим loop."""
    if not any(Path(n).suffix.lower() in media.IMAGE_EXTS for n in (names or [])):
        return False
    return not await asyncio.to_thread(llm.vision_supported)


class DetachIn(BaseModel):
    thread_id: str
    name: str  # имя файла (basename), как показано в чипе


@app.post("/detach")
async def detach(inp: DetachIn) -> dict:
    """Убрать ранее приложенный файл из вложений треда (по имени). Чистим in-memory список (его
    читает прогон) и удаляем копию из session-стора. Идемпотентно: нет файла → просто count."""
    files = _THREAD_FILES.get(inp.thread_id, [])
    kept, removed = [], []
    for f in files:
        (removed if Path(f).name == inp.name else kept).append(f)
    _THREAD_FILES[inp.thread_id] = kept
    for f in removed:
        try:
            Path(f).unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 — копия в tmp/session, удалить best-effort
            pass
    return {"removed": [Path(f).name for f in removed], "count": len(kept)}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict:
    """Запись с микрофона → текст (STT). Фронт пишет аудио и шлёт сюда."""
    from src.security.attachments import MAX_BYTES, validate
    from fastapi import HTTPException
    ext = Path(file.filename or "audio.webm").suffix.lower() or ".webm"
    if ext not in {'.webm', '.wav', '.mp3', '.ogg', '.m4a', '.flac'}:
        raise HTTPException(400, 'Unsupported audio type')
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES: raise HTTPException(413, 'Audio size limit exceeded')
    with tempfile.TemporaryDirectory(prefix='sea-record-') as folder:
        tmp = Path(folder)/('audio'+ext)
        tmp.write_bytes(data)
        tmp.chmod(0o600)
        try:
            validate(tmp)
            text = await asyncio.to_thread(media.transcribe_audio, str(tmp))
            return {"text": text or ""}
        except Exception as e:
            return {"text": "", "error": type(e).__name__}


# Десктоп (pywebview/WKWebView): getUserMedia НЕ поддерживается → пишем с мика на СЕРВЕРЕ через ffmpeg
# (avfoundation), как в TUI. start → запись, stop → стоп + расшифровка. Состояние по thread_id.
_REC: dict = {}


def _end_proc(proc) -> None:
    """Гарантированно завершить процесс записи и ОТПУСТИТЬ микрофон: SIGTERM → ждём чуть →
    SIGKILL, если не умер. Без kill-фолбэка ffmpeg иногда игнорит SIGTERM и держит мик висяком."""
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:  # noqa: BLE001 — не умер по-хорошему → жёстко
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            pass


def _find_ffmpeg() -> str | None:
    """ffmpeg по PATH, иначе в стандартных местах. ВАЖНО для .app: из Launchpad PATH урезан
    (/usr/bin:/bin:…, без /opt/homebrew/bin) → shutil.which не находит установленный brew-ffmpeg."""
    import os as _os
    import shutil
    p = shutil.which("ffmpeg")
    if p:
        return p
    for c in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg",
              str(Path.home() / "homebrew" / "bin" / "ffmpeg")):
        if _os.path.exists(c):
            return c
    return None


@app.on_event("shutdown")
def _release_mic_on_exit() -> None:
    """Закрыли приложение во время записи → отпустить микрофон (иначе ffmpeg-сирота держит мик)."""
    for proc, _wav in list(_REC.values()):
        _end_proc(proc)
    _REC.clear()


@app.post("/voice/start")
async def voice_start(thread_id: str) -> dict:
    import subprocess
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return {"ok": False, "error": "ffmpeg не найден (brew install ffmpeg)"}
    if thread_id in _REC:
        return {"ok": True}  # уже пишем
    wav = Path(tempfile.gettempdir()) / f"selfext_voice_{thread_id}.wav"
    try:
        proc = subprocess.Popen(
            # -t 300: страховка от утечки мика — ffmpeg САМ остановится через 5 мин, даже если
            # /voice/stop не пришёл (закрыли окно/сбой). Иначе процесс держит микрофон бесконечно.
            [ffmpeg, "-y", "-loglevel", "error", "-f", "avfoundation", "-i", ":0",
             "-ac", "1", "-ar", "16000", "-t", "300", str(wav)],
            stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    _REC[thread_id] = (proc, str(wav))
    return {"ok": True}


@app.post("/voice/stop")
async def voice_stop(thread_id: str) -> dict:
    import os as _os
    rec = _REC.pop(thread_id, None)
    if not rec:
        return {"text": ""}
    proc, wav = rec
    _end_proc(proc)  # terminate → wait → SIGKILL: гарантированно отпустить микрофон
    text = ""
    try:
        if _os.path.exists(wav) and _os.path.getsize(wav) > 1200:
            text = await asyncio.to_thread(media.transcribe_audio, wav) or ""
    except Exception as e:  # noqa: BLE001
        return {"text": "", "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            _os.unlink(wav)
        except OSError:
            pass
    return {"text": text}


@app.get("/settings")
def get_settings() -> dict:
    """Текущие настройки для панели GUI (ключ не раскрываем — только источник)."""
    return {
        "provider": cli_config.get_cli("provider") or _cfg.get("provider", "openrouter"),
        "model": llm.model_for("fast"),
        "code_model": llm.model_for("code"),
        "deep_model": llm.model_for("deep"),
        "base_url": cli_config.get_cli("base_url") or "",
        "api_key_source": llm.api_key_source(),
        "work_mode": hitl.work_mode(),
        "force_mode": cli_config.get_cli("force_mode") or "",
        "searxng_url": cli_config.get_cli("searxng_url") or os.getenv("SEARXNG_URL", ""),
        "model_modalities": llm.model_modalities(),  # входные модальности модели (image/audio/…)
        "active": llm.active_summary(),
        "bridge_connected": browser_bridge.connected(),
        "bridge_token": browser_bridge.token(),
        "bridge_port": browser_bridge.PORT,
    }


@app.post("/settings")
def post_settings(s: SettingsIn) -> dict:
    """Сохранить настройки (persist в config.local.yml) + живая валидация ключа."""
    for key, val in (("provider", s.provider), ("model", s.model), ("code_model", s.code_model),
                     ("deep_model", s.deep_model), ("force_mode", s.force_mode)):
        if val is not None:
            cli_config.set_cli(key, val or None)
    if s.base_url is not None:
        cli_config.set_cli("base_url", s.base_url or None)
    if s.api_key is not None:
        cli_config.set_cli("api_key", s.api_key or None)
    if s.work_mode is not None:
        cli_config.set_cli("work_mode", s.work_mode)
        hitl.set_work_mode(s.work_mode)
    if s.searxng_url is not None:
        cli_config.set_cli("searxng_url", s.searxng_url or None)
        os.environ["SEARXNG_URL"] = s.searxng_url or ""  # живо: веб/image-поиск подхватят сразу
    llm.set_provider(cli_config.get_cli("provider"), cli_config.get_cli("model"))
    rebuild_llms()
    # Модель сменилась → один раз спрашиваем у OpenRouter её модальности (image/audio/…) и запоминаем.
    if s.provider is not None or s.model is not None:
        llm.remember_modalities()
    ok, msg = llm.validate_credentials()
    return {"ok": ok, "message": msg, "active": llm.active_summary(),
            "api_key_source": llm.api_key_source(), "work_mode": hitl.work_mode()}


@app.get("/diagnose")
def diag(user_id: str = "local") -> dict:
    d = diagnose(memory_store, user_id)
    d["skill_health"] = skill_health.all_health()       # per-skill вызовы/сбои/статус
    d["skills_degraded"] = skill_health.degraded()      # кандидаты на самопочинку
    return d


@app.get("/memory/facts")
def facts(user_id: str = "local") -> list[dict]:
    return [dict(f) for f in memory_store.get_facts(user_id)]


@app.get('/security/audit')
async def security_audit():
    from src.security.audit import audit
    return await asyncio.to_thread(audit, network=True)


@app.get("/memory/goal")
def goal(user_id: str = "local") -> dict:
    g = memory_store.get_active_goal(user_id)
    if not g:
        return {"active": False}
    return {"active": True, "aim": g["aim"], "criteria": memory_store.goal_criteria(g)}


@app.get("/traces")
def traces(hours: float = 24.0) -> list[dict]:
    return [dict(s) for s in trace_store.node_stats(hours)]


def main() -> None:
    import os

    import uvicorn

    # Локальное приложение: бэкенд слушает LOOPBACK по умолчанию (как desktop.py:HOST=127.0.0.1).
    # LAN requires a strong token, explicit allowed hosts, and TLS at this server.
    host = os.getenv("AGENT_BIND_HOST", "127.0.0.1")
    validate_bind(host)
    uvicorn.run(app, host=host, port=8000, proxy_headers=False,
                ssl_certfile=os.getenv('AGENT_TLS_CERT'), ssl_keyfile=os.getenv('AGENT_TLS_KEY'))


if __name__ == "__main__":
    main()
