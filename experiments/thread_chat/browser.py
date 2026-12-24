"""Run as a standalone process with PYTHONPATH=tests. Serve the built UI in-process."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from playwright.async_api import async_playwright
from test_swarm_search import Lab, Script

from src.coding import harness
from src.coding.budget import budget_for
from src.coding.semantic_router import Selection
from src.coding.thread_chat import Reply
from src.coding.workflows import automatic_swarm
from src.interface import server
from src.runtime import hitl


async def main():
    os.environ["AGENT_CHATS_DB"] = ":memory:"
    if not (server._DIST / "index.html").is_file():
        raise FileNotFoundError("Run npm run build in frontend first")
    gate = asyncio.Event()
    entered = asyncio.Event()
    done = asyncio.Event()
    interruptions = []

    class Model(Script):
        async def __call__(self, messages, schema, effort):
            if schema is Selection:
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return Selection(routes="update")
            if schema is Reply:
                with budget_for(self).reserve(100) as reservation:
                    reservation.sent = True
                return Reply(answer="Ответ между шагами")
            if not self.n:
                entered.set()
                await gate.wait()
            if self.n == 1:
                try:
                    await done.wait()
                except asyncio.CancelledError:
                    interruptions.append(True)
                    raise
            return await super().__call__(messages, schema, effort)

    hitl.set_work_mode("auto")
    cfg = automatic_swarm(
        {
            "model": "tiny",
            "checks": {"unit": ["unit"]},
            "planning": "adaptive",
            "max_turns": 6,
            "bounded_build": True,
            "orchestration": {
                "enabled": True,
                "local_slots": 2,
                "cloud_slots": 2,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 10,
                    "integration_calls": 6,
                    "consult_after": 0,
                },
            },
        }
    )
    with TemporaryDirectory() as d:
        old = harness.CodingHarness

        def controlled_harness(root):
            return old(
                Path(d), config=cfg, model=Model(original="pass"), workspace_factory=Lab
            )

        harness.CodingHarness = controlled_harness
        async with (
            async_playwright() as pw,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app),
                base_url="http://localhost",
            ) as client,
        ):
            browser = await pw.chromium.launch()
            page = await browser.new_page()
            page.set_default_timeout(10000)

            async def local(route):
                r = route.request
                if not r.url.startswith("http://localhost/"):
                    return await route.abort()
                res = await client.request(
                    r.method,
                    r.url,
                    content=r.post_data_buffer,
                    headers={"content-type": "application/json"},
                )
                await route.fulfill(
                    status=res.status_code,
                    content_type=res.headers.get("content-type"),
                    body=res.content,
                )

            await page.route("**/*", local)
            await page.goto("http://localhost/")
            box = page.locator("textarea").last

            async def send(t):
                await box.fill(t)
                await box.press("Enter")

            await send("Create answer.txt and check it")
            await asyncio.wait_for(entered.wait(), 4)
            await send("Как дела?")
            await page.get_by_text("Активных веток", exact=False).wait_for()
            await send("Почему такой метод?")
            await page.get_by_text("Отвечу между шагами", exact=False).wait_for()
            await page.get_by_role("button", name="New chat").click()
            await page.get_by_text(
                "Create answer.txt and check it", exact=True
            ).first.click()
            await page.get_by_text("Как дела?", exact=True).wait_for()
            gate.set()
            await page.get_by_text("Ответ между шагами", exact=True).wait_for()
            await send("Обратная совместимость обязательна")
            await page.get_by_text("Уточнение принято", exact=False).wait_for()
            done.set()
            await page.get_by_text("finished", exact=False).first.wait_for()
            assert await page.get_by_text("Как дела?", exact=True).count() == 1
            assert await page.get_by_text("Ответ между шагами", exact=True).count() == 1
            assert await page.get_by_text("Обратная совместимость обязательна", exact=True).count() == 1
            assert len(interruptions) == 1
            print(
                "PASS: React + ASGI + CodingHarness, interrupted generation, reattached thread"
            )
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
