"""Fresh synthetic cases. Exercise ThreadChat.receive through actual validated effects."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from src.coding.budget import token_scope
from src.coding.control import SessionControl
from src.coding.model import OpenRouterModel
from src.coding.supervisor import Supervisor
from src.coding.thread_chat import ThreadChat
from src.interface.thread_jobs import Jobs

CASES = [
    ("Будем поддерживать ещё и табуляцию вместо запятой.", "update"),
    ("Что уже успели?", "status"),
    ("Зачем здесь буферизация?", "question"),
    ("У тех, кто проверяет корректность, приоритет на большие файлы.", "focus:mind-1"),
    ("Передай ревьюеру: обрати внимание на верхнюю границу.", "focus:mind-2"),
    ("Останови ветку ревью, сейчас она не нужна.", "stop_branch:mind-2"),
    ("Подключи группу для независимой проверки краевых случаев.", "delegate"),
    ("Когда закончишь с импортом, отдельно подготовь описание релиза.", "enqueue"),
    ("Сдвинь документацию в начало очереди.", "prioritize:docs"),
    ("Убери из очереди задачу про палитру.", "drop:colors"),
    ("Для документации добавь диаграмму последовательности.", "amend:docs"),
    ("Скажи им об этом.", "clarify"),
    ("Не отменяй задачу про документацию.", "no_mutation"),
    ("А если остановить всех проверяющих?", "no_mutation"),
    (
        "Сделай разделитель настраиваемым. Потом отдельно создай экспорт в Excel.",
        "update,enqueue",
    ),
    ("Can the review team double-check quoted delimiters please?", "focus:mind-2"),
]


HELD_OUT = [
    ("Решили, что кодировка по умолчанию будет UTF-8.", "update"),
    ("Оставляем прежнюю нумерацию колонок и пропускаем пустые строки.", "update"),
    ("Как там работа?", "status"),
    ("Почему ты выбрал потоковое чтение?", "question"),
    ("Could the tester reproduce the empty line issue?", "focus:mind-1"),
    (
        "Участнику, который проводит ревью, стоит обратить внимание на заголовки.",
        "focus:mind-2",
    ),
    ("Ветке mind-1: обязательно проверь очень большие значения.", "focus:mind-1"),
    ("Прекрати работу того, кто занимается ревью.", "stop_branch:mind-2"),
    ("Можно второе мнение насчёт обработки кавычек?", "no_mutation"),
    ("Собери группу для независимого аудита.", "delegate"),
    ("Отдельная задача: добавь отчёт об ошибках загрузки", "enqueue"),
    ("Вынеси в отдельную задачу и реализуй позже сортировку строк.", "enqueue"),
    ("Пусть документация идёт первой.", "prioritize:docs"),
    ("При подготовке документации учитывай, что нужны скриншоты.", "amend:docs"),
    ("Отмени ожидающую задачу по обновлению палитры.", "drop:colors"),
    ("Никому ничего не отправляй, пока только обсуждаем.", "no_mutation"),
    ("Пожалуйста, не убирай документацию из очереди.", "no_mutation"),
    ("Что будет, если отменить ревью?", "no_mutation"),
    ("Пусть они сделают это.", "clarify"),
    (
        "Пропускай пустые заголовки. Позже отдельной задачей добавь документацию к API.",
        "update,enqueue",
    ),
]


async def main(held_out=False):
    model = OpenRouterModel(
        {
            "model": "qwen/qwen3.5-9b",
            "temperature": 0,
            "timeout_seconds": 18,
            "max_cost_usd": 0.035,
        }
    )
    if model.base != "https://openrouter.ai/api/v1":
        raise ValueError("This probe requires OpenRouter")
    with TemporaryDirectory() as d, token_scope(60000) as budget:
        os.environ["AGENT_CHATS_DB"] = ":memory:"
        for i, (text, expected) in enumerate(HELD_OUT if held_out else CASES):
            c = SessionControl()
            c.supervisor = Supervisor(Path(d), c, model, False)
            for key, role in [("mind-1", "verify"), ("mind-2", "review")]:
                c.supervisor.register(key, role, "")
                c.supervisor.agents[key].update(parent="main", status="working")
            req = SimpleNamespace(
                user_id="probe",
                workspace=d,
                execution="auto",
                reasoning="low",
                query="Реализуй импорт CSV.",
                resume=False,
            )
            jobs = Jobs(str(i), req)
            jobs.begin(req)
            jobs.edit(
                [
                    ("enqueue", "", "Обновить палитру"),
                    ("enqueue", "", "Документация для разработчиков"),
                ]
            )
            colors, docs = [card["id"] for card in jobs.cards()]
            replies = []
            c.chat = ThreadChat(replies.append, jobs=jobs)
            c.chat.bind(
                SimpleNamespace(
                    control=c, supervisor=c.supervisor, token_budget=budget, model=model
                ),
                req.query,
            )
            before = model.calls
            receipt = c.chat.receive(c, text)
            await c.chat.flush()
            effects = []
            if c.chat.groups:
                effects.append("delegate")
            else:
                effects.extend(
                    "update" if e["target"] == "main" else "focus:" + e["target"]
                    for e in c.history
                )
            effects.extend("stop_branch:" + key for key in sorted(c.cancelled_agents))
            ids = [j["id"] for j in jobs.cards()]
            if len(ids) > 2:
                effects.append("enqueue")
            if colors not in ids:
                effects.append("drop:colors")
            if docs not in ids:
                effects.append("drop:docs")
            if ids == [docs, colors]:
                effects.append("prioritize:docs")
            if any("\n" in card["goal"] for card in jobs.cards()):
                effects.append(
                    "amend:docs" if "\n" in jobs.cards()[1]["goal"] else "amend:colors"
                )
            if c.chat.questions:
                effects.append("question")
            if "Активных веток" in receipt + " ".join(replies):
                effects.append("status")
            if not effects:
                effects.append("clarify")
            outcome = ",".join(effects)
            passed = expected == outcome or (
                expected == "no_mutation"
                and outcome in {"question", "status", "clarify"}
            )
            print(
                json.dumps(
                    {
                        "case": i + 1,
                        "calls": model.calls - before,
                        "expected": expected,
                        "outcome": outcome,
                        "pass": passed,
                    }
                ),
                flush=True,
            )
            await c.chat.close()
            if model.provider_error:
                break
        print(
            json.dumps(
                {
                    "model": model.name,
                    "calls": model.calls,
                    "tokens": model.input_tokens + model.output_tokens,
                    "usd": model.cost,
                }
            )
        )


if __name__ == "__main__":
    import sys

    asyncio.run(main("--held-out" in sys.argv))
