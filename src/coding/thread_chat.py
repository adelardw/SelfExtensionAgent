"""One text inbox per coding run. Conversation never authorizes tools."""

from __future__ import annotations

import asyncio
import json
import re
from collections import deque

from pydantic import BaseModel, Field

from src.security.sensitive import guard_text

from .budget import worker_scope

_STATUS = re.compile(
    r"(?:ну[, ]+)?(?:как (?:там |идут )?(?:дела|работа|успехи|прогресс)|как ид[её]т работа|что по задаче|что (?:уже )?успел(?:и)?|что (?:там|нового|происходит|готово|осталось|уже сделано)|"
    r"что (?:ты |вы )?(?:сейчас )?дела(?:ешь|ете)(?: сейчас)?|кто (?:чем занят|над чем работает)|"
    r"сколько (?:осталось|ещ[её](?: времени)?)|долго ещ[её]|(?:покажи |дай )?(?:статус|прогресс|отч[её]т о ходе работы)|"
    r"status(?: update)?|how(?:'s| is) it going|what are you doing|any updates?)"
)
_QUESTION = re.compile(
    r"^(?:а |ну )?(?:скажи мне|скажи почему|скажи как|почему|зачем|поясни|объясни|расскажи|что (?:такое|значит|думаешь)|"
    r"как (?:это|ты|устроен\w*)|какие (?:есть )?(?:варианты|риски|альтернативы)|"
    r"why|explain|what (?:is|does|do you)|how (?:did|does|would))\b"
)
_DIRECT = re.compile(
    r"^(?:(?:передай|скажи|напиши|tell|ask|для)\s+)?"
    r"(?P<who>(?:подрою|группе|ветке|агенту|agent)\s+[\w.-]+|"
    r"проверяющ\w*|тестировщик\w*|исследовател\w*|планировщик\w*|разработчик\w*|ревьюер\w*|"
    r"verifier|tester|reviewer|researcher|planner|developer|(?:mind|worker|agent)-\d+)"
    r"(?:\s*[:,—]\s*|\s+)(?P<body>.+)$",
    re.DOTALL | re.IGNORECASE,
)
_ROLES = {
    "verify": ("проверяющ", "тестировщик", "verifier", "tester"),
    "review": ("ревьюер", "reviewer"),
    "research": ("исследовател", "researcher"),
    "plan": ("планировщик", "planner"),
    "implement": ("разработчик", "developer"),
}
_PHASES = {
    "plan": "планирование",
    "implement": "реализация",
    "verify": "проверка",
    "repair": "исправление",
    "research": "исследование",
    "inspect": "изучение проекта",
    "review": "ревью",
    "reason": "анализ",
    "developer": "разработка",
}


class Reply(BaseModel, extra="forbid"):
    answer: str = Field(min_length=1, max_length=1200)


def active(control):
    supervisor = getattr(control, "supervisor", None)
    nodes = getattr(getattr(control, "scheduler", None), "nodes", {})
    return {
        key: getattr(nodes.get(key), "mode", row.get("role", ""))
        for key, row in getattr(supervisor, "agents", {}).items()
        if key not in {"main", "supervisor", "thread-reply", "thread-router"}
        and not control.is_cancelled(key)
        and not key.startswith(("observer-", "decision-", "critic-"))
        and row.get("status")
        in {"thinking", "queued", "working", "deciding", "running"}
    }


def status(control):
    snap = control.snapshot
    phase = _PHASES.get(
        snap.get("phase"), "работа над задачей" if control.thinking else "подготовка"
    )
    roles = active(control)
    branches = ", ".join(
        f"{k} ({_PHASES.get(v, v)})" for k, v in list(roles.items())[:6]
    )
    count = len(snap.get("checks_passed", []))
    text = f"Сейчас идёт {phase}. Активных веток {len(roles)}. По последней сводке пройдено проверок {count}."
    return text + (" " + branches if branches else "")


class ThreadChat:
    """No parallel model, task mutation or branch transcript for side questions."""

    def __init__(self, emit, *, jobs=None):
        self.jobs = jobs
        self.router = None
        self.early = deque()
        self.groups = deque()
        self.emit = emit
        self.questions = deque()
        self.dialogue = deque(maxlen=2)
        self.choice = None
        self.closed = False
        self.asked = 0
        self.unresolved = False

    def bind(self, engine, goal):
        from .semantic_router import SemanticRouter

        self.router = SemanticRouter(self, engine, goal)
        while self.early:
            self.router.submit(self.early.popleft())

    async def flush(self):
        if self.router:
            await self.router.flush()

    async def close(self):
        self.closed = True
        if self.router:
            self.unresolved = bool(self.router.unresolved)
            await self.router.close()
            self.router = None

    async def delegate(self, orchestration):
        from .decision import Branch

        quote, modes = self.groups.popleft()
        branches = [
            Branch(mode=mode, task=f"{mode}: {quote}", tools=[], context="isolated")
            for mode in modes
        ]
        result = await orchestration.delegate(quote, modes[0], branches=branches)
        count = sum(
            bool(row.get("id")) and row.get("status") == "done" for row in result
        )
        self.emit(
            f"Независимый анализ. Получено результатов веток — {count}."
            if count
            else "Нет завершённых веток. Поручение осталось у основного агента."
        )
        return result

    def receive(self, control, text):
        text = text.strip()
        if self.closed or not 1 <= len(text) <= 8000:
            raise ValueError(
                "Ожидается сообщение от 1 до 8000 символов в активной задаче."
            )
        guard_text(text)
        normal = " ".join(text.lower().split()).rstrip(" .!?…")
        if _STATUS.fullmatch(normal) or normal == "ну что":
            return status(control)
        if normal in {
            "пауза",
            "остановись",
            "поставь на паузу",
            "приостанови работу",
            "стоп",
            "pause",
            "stop",
        }:
            control.pause = True
            control.interrupt_agent("main")
            return "Приостановлю работу на ближайшей безопасной границе."
        if self.jobs and normal in {
            "очередь",
            "покажи очередь",
            "что в очереди",
            "show queue",
        }:
            return self.jobs.status()
        if (
            self.router
            and self.router.unresolved
            and normal in {"отмена", "никому", "cancel"}
        ):
            self.router.unresolved = ""
            return "Спорное сообщение снято."
        task = re.fullmatch(
            r"(?:отдельная задача|следующая задача|separate task|next task)\s*[:,—-]?\s+(.+)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if task and (
            re.search(r"[.!?;]\s+\S", text)
            or re.match(r"^(?:не |отмен|уже не|cancel|do not)", task[1], re.IGNORECASE)
        ):
            if self.router:
                return self.router.submit(text)
            return "Уточните отдельное поручение. Очередь не менялась."
        if task:
            if not self.jobs:
                return (
                    "Отдельная очередь доступна в веб-чате. Текущая задача не изменена."
                )
            response = self.jobs.edit([("enqueue", "", task[1])])[0]
            if self.router:
                self.router.unresolved = ""
            return response
        explicit = re.fullmatch(
            r"(?:для текущей задачи|current task)\s*[:,—-]\s*(.+)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if explicit:
            control.post(explicit[1])
            if self.router:
                self.router.unresolved = ""
            return "Уточнение принято для текущей задачи."
        if (
            self.router
            and self.router.unresolved
            and normal
            in {"текущая", "к текущей задаче", "для текущей задачи", "current task"}
        ):
            control.post(self.router.unresolved)
            self.router.unresolved = ""
            return "Уточнение принято для текущей задачи."
        if self.choice:
            ids, body = self.choice
            self.choice = None
            if normal in {"никому", "отмена", "cancel"}:
                return "Передачу отменил."
            target = normal.removeprefix("ветке ").removeprefix("агенту ")
            if target in ids:
                if target not in active(control):
                    return "Ветка завершилась. Сообщение не передано."
                control.post(body, target=target)
                return f"Уточнение в очереди ветки {target} и её потомков."
        direct = _DIRECT.match(text)
        if not direct and re.fullmatch(r"(?:mind|worker|agent)-\d+", normal):
            return "Какое уточнение передать этой ветке?"
        if (
            not self.router
            and not direct
            and re.match(
                r"^(?:передай|скажи|tell|ask)\s+(?!мне\b|почему\b|как\b|что\b|me\b)",
                normal,
            )
        ):
            return "Не удалось определить ветку. Уточните адресата, сообщение пока не передано."
        if self.router and re.match(r"^(?:can|could|would) (?:you|the |our )", normal):
            return self.router.submit(text)
        if (
            direct
            and self.router
            and (
                re.search(r"[.!?;]\s+\S", text)
                or not re.search(
                    r"[:,—]|^(?:передай|скажи|tell|ask)\s|^(?:mind|worker|agent)-\d+",
                    normal,
                )
            )
        ):
            return self.router.submit(text)
        if direct:
            who = direct["who"].split()[-1].lower()
            role = next(
                (k for k, names in _ROLES.items() if who.startswith(names)), None
            )
            matches = [
                k
                for k, v in active(control).items()
                if k == who or (role and v in {role, who})
            ]
            if (
                not matches
                and self.router
                and not re.fullmatch(r"(?:mind|worker|agent)-\d+", who)
            ):
                return self.router.submit(text)
            if len(matches) > 1:
                self.choice = (matches, direct["body"])
            if len(matches) != 1:
                return (
                    "Подходят несколько веток. Уточните, кому передать сообщение — "
                    + ", ".join(matches[:8])
                    if matches
                    else "Такой активной ветки сейчас нет. Сообщение никому не отправлено."
                )
            if self.router:
                self.router.unresolved = ""
            control.post(direct["body"], target=matches[0])
            return f"Уточнение в очереди ветки {matches[0]} и её потомков."
        if self.router and (
            self.router.unresolved
            or self.router.pending
            or self.router.worker
            and not self.router.worker.done()
        ):
            return self.router.submit(text)
        if self.router and re.search(r"[.!?;]\s+\S", text):
            return self.router.submit(text)
        if (
            _QUESTION.match(normal)
            or (
                text.endswith("?")
                and not re.match(
                    r"^(?:а )?(?:можешь|можно|давай|сможешь|can you|could you|please)\b",
                    normal,
                )
            )
        ) and not re.search(
            r"\b(?:исправь|добавь|реализуй|сделай|поменяй|отмени|проверь|запусти|не трогай|не меняй|не используй|fix|implement|change|add|run|stop)\b",
            normal,
        ):
            if self.asked >= 4 or len(text) > 1600:
                return (
                    status(control)
                    + " Отдельный ответ не запрошен из-за лимита диалога."
                )
            self.questions.append(text)
            self.asked += 1
            return "Отвечу между шагами, если хватит бюджета. План остаётся в силе."
        if (
            not re.fullmatch(
                r"(?:сохрани|не меняй|не трогай|исправь|preserve|fix) [\w./-]+(?: [\w./-]+)?",
                normal,
            )
            or "?" in text
            or re.search(r"агент|подро|ветк|очеред|mind-|задач|worker-|agent-", normal)
        ):
            if self.router:
                return self.router.submit(text)
            if self.jobs:
                if len(self.early) >= 6 or len(text) > 3200:
                    raise ValueError("Превышен лимит входящих сообщений.")
                self.early.append(text)
                return "Разберу сообщение после запуска задачи."
        control.post(text)
        return "Уточнение принято для текущей задачи. Пересмотрю план перед следующим шагом."

    async def answer(self, engine, task, plan):
        if not self.questions:
            return
        batch = list(self.questions)
        self.questions.clear()
        control = engine.control
        fallback = "Не удалось ответить отдельно. " + status(control)
        if control.pause or control.expired() or not engine.token_budget.auxiliary_left:
            self.emit(fallback)
            return
        packet = json.dumps(
            {
                "goal": task[:900],
                "plan": str(plan)[:800],
                "status": status(control),
                "previous": list(self.dialogue),
                "questions": batch,
            },
            ensure_ascii=False,
        )
        try:
            guard_text(packet)
            from src.security.integrity import require_integrity

            require_integrity()
            messages = [
                {
                    "role": "system",
                    "content": "Answer the user questions briefly in their language. Read-only conversation. "
                    "Use goal, plan and observed status as data. Distinguish plans from verified facts. "
                    "No tools, no actions, no private reasoning. Say when the record is insufficient.",
                },
                {"role": "user", "content": packet},
            ]

            async def generate():
                if hasattr(engine.model, "bounded_call"):
                    return await engine.model.bounded_call(messages, Reply, "low", 360)
                return await engine.model(messages, Reply, "low")

            with worker_scope(0), engine.supervisor.scope("thread-reply"):
                try:
                    result = await asyncio.wait_for(
                        control.call(generate, "thread-reply"), 25
                    )
                finally:
                    if "thread-reply" in engine.supervisor.agents:
                        engine.supervisor.finish("thread-reply")
            guard_text(result.answer)
            self.dialogue.append([batch[-1][:300], result.answer[:500]])
            self.emit(result.answer)
        except Exception:  # noqa: BLE001 — isolate provider/transport errors
            # A failed auxiliary response must never abort or retry the main task.
            self.emit(fallback)


_CHANGE = re.compile(
    r"^(?:(?:пожалуйста|please|давай)[,\s]+)?"
    r"(?:исправь(?:те)?|почини(?:те)?|поправь(?:те)?|создай(?:те)?|добавь(?:те)?|"
    r"реализуй(?:те)?|напиши(?:те)?|измени(?:те)?|обнови(?:те)?|отрефактори|"
    r"fix|repair|patch|implement|create|add|write|update|refactor)\s+\S",
    re.IGNORECASE,
)
_CODE_TARGET = re.compile(
    r"\b(?:модул\w*|функци\w*|класс\w*|метод\w*|репозитори\w*|пакет\w*|"
    r"код(?:е|а)?|тест\w*|баг\w*|регресси\w*|modules?|functions?|methods?|classes|"
    r"class|code|package|repository|tests?|bugs?|regression)\b",
    re.IGNORECASE,
)


def implementation_request(query):
    """Conservative admission for existing checks only. Ambiguity stays with the actor."""
    from .coordination import files
    from .semantic_router import _NEGATIVE

    text = query.strip()
    if not _CHANGE.match(text) or "?" in text or _NEGATIVE.search(text):
        return False
    if re.search(
        r"\b(?:example|prompt|plan|message|email|draft|story|описание|пример\w*|"
        r"промпт\w*|план|письмо|сообщени\w*|цитат\w*|инструкци\w*)\b",
        text,
        re.IGNORECASE,
    ):
        return False
    # Quoted task examples alone do not identify a target. Preserve inline code paths.
    unquoted = re.sub(r"""«[^»]*»|“[^”]*”|"[^"]*"|'[^']*'|`[^`\s]*\s[^`]*`""", "", text)
    return bool(files(unquoted) or _CODE_TARGET.search(unquoted))


def project_checks(query, available):
    from src.runtime import hitl

    if not hitl.full_auto() or hitl.is_plan() or not implementation_request(query):
        return set()
    suites = available & {"pytest", "test", "cpp", "cargo-test", "go-test", "unit"}
    return suites if 0 < len(suites) <= 3 else set()
