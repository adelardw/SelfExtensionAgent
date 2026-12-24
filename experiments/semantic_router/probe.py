"""Opt-in live intent probe. All goal, branch, queue and message data are synthetic."""

import asyncio
import json
from types import SimpleNamespace

from src.coding.budget import token_scope
from src.coding.control import SessionControl
from src.coding.model import OpenRouterModel
from src.coding.thread_chat import ThreadChat

CASES = [
    ("Те, кто гоняет тесты, пусть проверят пустой ввод.", "focus:mind-1"),
    ("Ветку с ревью можно свернуть, тесты пусть идут.", "stop_branch:mind-2"),
    ("Собери подрой и независимо изучите два риска нового формата.", "delegate"),
    ("После импорта ещё отдельно сделай страницу справки.", "enqueue"),
    ("Вынеси инструкцию пользователя вперёд остальных.", "prioritize:abc123456789"),
    ("Для инструкции пользователя ещё нужны два примера.", "amend:abc123456789"),
    ("Сними из очереди задачу про иконку.", "drop:def987654321"),
    ("Старый формат импорта тоже придётся поддержать.", "update"),
    ("Кинь им это.", "clarify"),
    ("Не надо пока отменять тесты. Сколько уже готово?", "status"),
    ("Can you explain the current approach without changing it?", "question"),
    (
        "Сохрани старый формат. Потом отдельной задачей сделай экспорт.",
        "update,enqueue",
    ),
]


async def main():
    model = OpenRouterModel(
        {
            "model": "qwen/qwen3.5-9b",
            "max_cost_usd": 0.035,
            "temperature": 0,
            "timeout_seconds": 18,
            "max_output_tokens": 512,
        }
    )
    if model.base != "https://openrouter.ai/api/v1":
        raise ValueError("This probe requires OpenRouter")
    c = SessionControl()
    cards = [
        {"id": "abc123456789", "goal": "Инструкция пользователя"},
        {"id": "def987654321", "goal": "Иконка приложения"},
    ]
    chat = ThreadChat(print, jobs=SimpleNamespace(cards=lambda: cards))
    from contextlib import nullcontext

    supervisor = SimpleNamespace(agents={}, scope=lambda key: nullcontext())
    branches = {
        "mind-1": {"role": "verify", "parent": "main"},
        "mind-2": {"role": "review", "parent": "main"},
    }
    with token_scope(45000) as budget:
        engine = SimpleNamespace(
            control=c, model=model, token_budget=budget, supervisor=supervisor
        )
        for i, (text, expected) in enumerate(CASES):
            chat.bind(engine, "Добавь импорт таблиц.")
            try:
                result = await chat.router.classify(text, branches)
                actions = ",".join(
                    a.action + (":" + a.target if a.target else "")
                    for a in result.intents
                )
                if len(result.intents) > 1 and "".join(
                    a.quote for a in result.intents
                ).replace(" ", "") != text.replace(" ", ""):
                    actions = "bad partition"
            except Exception as exc:  # noqa: BLE001 - report only type and status
                actions = type(exc).__name__ + str(
                    getattr(exc, "details", {}).get("status", "")
                )
            print(
                json.dumps({"case": i + 1, "expected": expected, "returned": actions}),
                flush=True,
            )
            if model.provider_error or not model.calls:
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
    asyncio.run(main())
