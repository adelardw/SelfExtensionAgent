"""Stateless, serial per trajectory. No host tools, uploaded files or free text logs."""

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from .tasks import SYSTEM, check

MODELS = {
    "q9": ("qwen/qwen3.5-9b", "primeintellect"),
    "m3": ("mistralai/ministral-3b-2512", "mistral"),
}
LIMITS = {"calls": 8, "tokens": 48000, "output": 448, "usd": 0.010, "seconds": 150}


class Halt(Exception):
    pass


@tool
def submit(starts: list[int]) -> str:
    """Check a complete schedule. starts[i] is the start cycle of row i."""
    raise NotImplementedError


SUBMIT = convert_to_openai_tool(submit)


def clean(starts):
    if (
        type(starts) is list
        and len(starts) <= 64
        and all(type(t) is int and abs(t) < 10000 for t in starts)
    ):
        return starts
    return None


class Meter:
    def __init__(self, client, model):
        self.client, self.model = client, model
        self.calls = []
        self.start = time.monotonic()
        self.lock = asyncio.Lock()
        self.done = False
        self.failure = None

    async def ask(self, messages, tools):
        async with self.lock:
            if self.done or self.failure or len(self.calls) >= LIMITS["calls"]:
                raise Halt
            name, provider = MODELS[self.model]
            payload = {
                "model": name,
                "messages": messages,
                "temperature": 0.2,
                "tools": tools,
                "max_tokens": LIMITS["output"],
                "stream": False,
                "provider": {
                    "only": [provider],
                    "allow_fallbacks": False,
                    "max_price": {"prompt": 0.15, "completion": 0.20},
                },
            }
            if self.model == "q9":
                payload["reasoning"] = {"enabled": False}
            upper = len(json.dumps(payload).encode()) + 512 + LIMITS["output"]
            if (
                upper + sum(c["tokens"] for c in self.calls) > LIMITS["tokens"]
                or upper * 2e-7 + sum(c["usd"] for c in self.calls) > LIMITS["usd"]
            ):
                self.failure = "capacity"
                raise Halt
            row = {"tokens": 0, "usd": 0, "status": "pending"}
            self.calls.append(row)
            start = time.monotonic()
            try:
                res = await self.client.post(
                    "https://openrouter.ai/api/v1/chat/completions", json=payload
                )
                if res.status_code != 200:
                    self.failure = f"http{res.status_code}"
                    raise Halt
                d = res.json()
                u = d["usage"]
                row.update(
                    tokens=u["total_tokens"],
                    input=u["prompt_tokens"],
                    output=u["completion_tokens"],
                    usd=u["cost"],
                    model=d["model"],
                    provider=d.get("provider"),
                    status="ok",
                )
                if (
                    not d["model"].startswith(name)
                    or row["tokens"] > upper
                    or not 0 <= row["usd"] <= upper * 2e-7
                ):
                    self.failure = "accounting"
                    raise Halt
                m = d["choices"][0]["message"]
                requests = []
                for i, c in enumerate(m.get("tool_calls") or []):
                    try:
                        args = json.loads(c["function"]["arguments"])
                    except (KeyError, ValueError, TypeError):
                        continue
                    if type(args) is dict:
                        requests.append(
                            {
                                "name": c["function"]["name"],
                                "args": args,
                                "id": c.get("id") or f"call{i}",
                            }
                        )
                row["tools"] = [
                    r["name"]
                    if r["name"] in [t["function"]["name"] for t in tools]
                    else "unknown"
                    for r in requests
                ]
                row["starts"] = (
                    clean(requests[0]["args"].get("starts"))
                    if len(requests) == 1 and requests[0]["name"] == "submit"
                    else None
                )
                return AIMessage(content=m.get("content") or "", tool_calls=requests)
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as e:
                self.failure = type(e).__name__
                raise Halt from None
            finally:
                row["ms"] = round(1000 * (time.monotonic() - start))
                if self.failure:
                    row["status"] = self.failure


class Adapter(BaseChatModel):
    meter: Any

    @property
    def _llm_type(self):
        return "bounded-openrouter"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

    def _generate(self, *args, **kwargs):
        raise RuntimeError("Async only")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        answer = await self.meter.ask(
            convert_to_openai_messages(messages), kwargs.get("tools", [])
        )
        # One schedule per API call in every arm.
        if len(answer.tool_calls) > 1 and any(
            c["name"] == "submit" for c in answer.tool_calls
        ):
            answer = AIMessage(content="Multiple submissions rejected")
        return ChatResult(generations=[ChatGeneration(message=answer)])


async def external(meter, task, arm):
    from deepagents import create_deep_agent
    from langchain.agents import create_agent
    from langchain_core.tools import StructuredTool

    out = SimpleNamespace(answer=None)

    def accept(starts):
        raw = meter.calls[-1]["starts"]
        if raw is None or raw != starts:
            return "Submit one complete integer list."
        bad = check(task, raw)
        meter.calls[-1]["graded"] = True
        if not bad:
            out.answer = raw
            meter.done = True
            return "Verified"
        return str(dict(list(bad.items())[:5]))

    helper = StructuredTool.from_function(
        accept,
        name="submit",
        description=submit.description,
        args_schema=submit.args_schema,
    )
    create = create_agent if arm == "langchain" else create_deep_agent
    app = create(model=Adapter(meter=meter), tools=[helper], system_prompt=SYSTEM)
    try:
        await app.ainvoke(
            {"messages": [{"role": "user", "content": json.dumps(task)}]},
            config={"recursion_limit": 50, "max_concurrency": 1},
        )
    except Halt:
        pass
    return out.answer
