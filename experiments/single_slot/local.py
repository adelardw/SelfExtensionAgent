"""Run a trusted Python task against one already running local llama.cpp model."""

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import ValidationError

from experiments.component_search.tasks import Task
from experiments.swarm_loops.run import SUITE, check, messages
from src.coding.budget import token_scope
from src.coding.model import build_local_model
from src.coding.swarm_search import Draft
from src.coding.workflows import select_backend
from src.security.integrity import inspect

from .controller import SingleSlot


async def solve(task, *, model, calls=2, port=8081):
    if inspect()["status"] != "verified":
        raise RuntimeError("Review core integrity before running")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid local port")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Provide the loaded model alias")
    if (
        not isinstance(task.goal, str)
        or not task.goal.strip()
        or not isinstance(task.tests, dict)
        or not all(isinstance(s, str) and s.strip() for s in task.tests.values())
    ):
        raise ValueError("Expected a goal and nonempty public tests per function")
    task = Task(task.domain, task.goal, dict(task.tests))
    for script in task.tests.values():
        compile(script, "<public>", "exec")
    config = select_backend({}, "llama_cpp", model, f"http://127.0.0.1:{port}/v1")
    engine = build_local_model(config)

    async def verify(label, src):
        return await check(task, label, src)

    async def propose(request):
        prompt = messages(task, request)
        # Keep the entire task atomic under fit_messages. A partial contract
        # could silently truncate the very test the next worker needs.
        prompt[-1]["content"] = json.dumps(
            {"task": json.loads(prompt[-1]["content"])}, ensure_ascii=False
        )
        try:
            draft = await engine(prompt, Draft, "low")
        except ValidationError:
            return ""
        return draft.content

    swarm = SingleSlot(task.tests, verify, propose, calls=calls, checks=24)
    with token_scope(9000 * calls) as budget:
        source = await swarm.run()
        if swarm.invalid:
            raise RuntimeError("Public verification inconclusive")
        return {
            "public_pass": source is not None,
            "source": source,
            "checks": swarm.spent,
            "roles": [e["role"] for e in swarm.events if e["kind"] == "ask"],
            "usage": engine.usage(),
            "budget": budget.packet(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", choices=sorted(SUITE))
    group.add_argument(
        "--task", type=Path, help="Trusted local JSON with goal and tests"
    )
    parser.add_argument("--model", required=True, help="Alias on llama-server")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--calls", type=int, default=2, choices=range(1, 5))
    opts = parser.parse_args()
    if opts.case:
        task = SUITE[opts.case]
    else:
        data = json.loads(opts.task.read_text(encoding="utf-8"))
        task = Task("swe", data["goal"], data["tests"])
    result = asyncio.run(
        solve(task, model=opts.model, port=opts.port, calls=opts.calls)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["public_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
