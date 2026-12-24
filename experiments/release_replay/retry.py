"""Exploratory follow-up. Same first completions, region edits and public feedback."""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import httpx

from src.harness import body_edit
from src.security.sensitive import guard_text

from . import run
from .score import normalize, read, validate

BASELINE = run.freeze
ORIGINAL_PROMPT = run.prompt


def freeze(folder):
    base = BASELINE(folder)
    data = (
        json.dumps(
            {
                "original": base,
                "files": {
                    p.name: run.sha(p.read_bytes())
                    for p in (
                        Path(__file__),
                        Path(body_edit.__file__),
                        Path(__file__).with_name("score.py"),
                    )
                },
                "modes": ["body"],
                "reuse": "first paid generation including its cost",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    path = folder / "retry.json"
    if path.exists() and path.read_text() != data:
        raise ValueError("Retry configuration changed")
    if not path.exists():
        path.write_text(data)
    return run.sha(data.encode())


async def propose(meter, root, c, mode, packet, actor, parent=None, role=None):
    messages = ORIGINAL_PROMPT(c, mode, packet)
    messages.append(
        {
            "role": "user",
            "content": "Fix the original defect: "
            + c.issue
            + " Check every public example before submitting. Retain all working code. Return just the corrected body in repair.",
        }
    )
    guard_text(json.dumps(messages))
    msg = await meter.ask(messages, [run.tool(mode)])
    req = msg.tool_calls
    args = req[0]["args"] if len(req) == 1 and req[0]["name"] == "repair" else {}
    raw = run.apply(c.code()[1], mode, args)
    guard_text(raw)
    body = normalize(c, raw)
    bad = (
        await run.grade(root, c, body)
        if body
        else {str(i): "InvalidOrUnchangedBody" for i in range(len(c.public))}
    )
    row = meter.calls[-1]
    row.pop("starts", None)
    row.update(
        actor=actor,
        parent=parent,
        role=role,
        body=body,
        bad=bad,
        unwrapped=raw != body and bool(body),
    )
    return row


async def followup(root, source, folder):
    from src.llm.llm import api_key

    base = BASELINE(source)
    plan = freeze(folder)
    sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=42
    ) as client:

        async def pair(model, k):
            async with sem:
                c = run.CASES[k]
                tag = f"{model}-{k}-body"
                old = validate(source, base, model, k, "body", "prefix")
                data = old["calls"][0]
                body = normalize(c, data["body"])
                first = {
                    **data,
                    "body": body,
                    "bad": await run.grade(root, c, body)
                    if body
                    else {
                        str(i): "InvalidOrUnchangedBody" for i in range(len(c.public))
                    },
                }
                file = folder / f"{tag}-prefix.json"
                updated = {
                    **old,
                    "plan": plan,
                    "calls": [first],
                    "original_sha": run.sha(data["body"].encode()),
                }
                if file.exists() and read(file) != updated:
                    raise ValueError("Changed first answer or public verdict")
                run.save(file, updated)
                arms = list(run.ARMS)
                random.Random(tag).shuffle(arms)
                for arm in arms:
                    file = folder / f"{tag}-{arm}.json"
                    if file.exists():
                        validate(folder, plan, model, k, "body", arm, first)
                        continue
                    meter = run.cloud.Meter(client, model)
                    meter.calls.append(first)
                    events = []
                    winner = None
                    start = time.monotonic()
                    try:
                        async with asyncio.timeout(
                            run.LIMITS["seconds"] - old["elapsed"]
                        ):
                            winner = await run.solve(
                                meter, root, c, "body", arm, events
                            )
                    except run.cloud.Halt:
                        meter.failure = meter.failure or "capacity"
                    except TimeoutError:
                        meter.failure = "timeout"
                    row = {
                        **updated,
                        "elapsed": round(old["elapsed"] + time.monotonic() - start, 4),
                        "calls": meter.calls,
                        "arm": arm,
                        "events": events,
                        "failure": meter.failure,
                        "answer": winner.source if winner else None,
                    }
                    run.save(file, row)
                    print(
                        tag,
                        arm,
                        len(meter.calls),
                        meter.failure or meter.calls[-1]["bad"],
                        flush=True,
                    )

        jobs = [(m, k) for m in run.cloud.MODELS for k in run.CASES]
        random.Random(901).shuffle(jobs)
        await asyncio.gather(*(pair(*job) for job in jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    with (
        patch.dict(run.cloud.LIMITS, run.LIMITS),
        patch.object(run, "generate", propose),
        run.runtime() as root,
    ):
        asyncio.run(followup(root, a.source, a.folder))
