"""Frozen first answer, serial actors and crossed edge interventions."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import httpx

from src.harness.edge_lattice import EdgeLattice
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive

from .cloud import LIMITS, MODELS, SUBMIT, Halt, Meter, external
from .tasks import SPECS, SYSTEM, build, check, replay

HERE = Path(__file__).parent
ARMS = (
    "single",
    "isolated",
    "horizontal",
    "vertical",
    "both",
    "auto",
    "blind",
    "neutral",
    "flat",
    "langchain",
    "deepagents",
)
FILES = [HERE / f for f in ("cloud.py", "tasks.py", "run.py")] + [
    Path("src/harness") / f
    for f in ("recursive.py", "failure_feedback.py", "edge_lattice.py")
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(folder):
    spec = {
        "models": MODELS,
        "arms": ARMS,
        "slots": 1,
        "limits": LIMITS,
        "repeat": 1,
        "tasks": {t: build(t)[0] for t in SPECS},
        "files": {f.name: digest(f) for f in FILES},
        "versions": {
            k: version(k) for k in ("langchain", "langgraph", "deepagents", "httpx")
        },
    }
    data = json.dumps(spec, sort_keys=True, indent=2) + "\n"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "plan.json"
    if file.exists() and file.read_text() != data:
        raise ValueError("Frozen experiment changed")
    if not file.exists():
        file.write_text(data)
    for name in SPECS:
        task, ref = build(name)
        if check(task, ref) or not replay(task, ref) or replay(task, [0] * len(ref)):
            raise ValueError(name)
    return digest(file)


async def prompt(meter, task, packet):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(task)},
    ]
    if packet:
        messages.append({"role": "user", "content": json.dumps(packet)})
    await meter.ask(messages, [SUBMIT])
    call = meter.calls[-1]
    call["packet"] = packet
    call["graded"] = True
    return call["starts"]


def grade(task, feedback, actor, starts):
    bad = check(task, starts)
    source = json.dumps(starts)
    allowed = set(feedback.search.checks)
    feedback.search.contract_checks[source] = (allowed - set(bad), set(bad))
    return Candidate(
        actor,
        source,
        not bad,
        str(dict(list(bad.items())[:5])) if bad else "",
        len(allowed) - len(bad),
    )


async def solve(meter, task, arm, events):
    feedback = Feedback(
        SimpleNamespace(
            checks=list(range(1 + len(task["rows"]) + task["deadline"])),
            contract_checks={},
            trace=[],
        )
    )
    initial = grade(task, feedback, "main", meter.calls[0]["starts"])
    if initial.passed:
        return initial
    remaining = LIMITS["calls"] - 1
    if arm == "single":
        best = initial
        for i in range(remaining):
            x = await prompt(
                meter,
                task,
                {
                    "draft": best.source,
                    "failure": best.error,
                    "instruction": "Correct this draft and submit a complete schedule.",
                },
            )
            c = grade(task, feedback, "main", x)
            meter.calls[-1].update(actor="main", parent=None, attempt=i + 1)
            if c.passed:
                return c
            if c.checks >= best.checks:
                best = c
        return None

    mode = "auto" if arm in {"neutral", "blind", "flat"} else arm
    r = Recursive(
        remaining,
        depth=1 if arm == "flat" else 3,
        width=2,
        exchange=mode,
        lattice=EdgeLattice() if mode == "auto" else None,
    )
    r.feedback = feedback

    async def dispatch(parent, jobs):
        out = []
        for j in jobs:
            if any(c.passed for c in out):
                return out + [None] * (len(jobs) - len(out))
            actor = f"w{len(meter.calls)}"
            packet = dict(j.context)
            if arm != "neutral":
                packet.update(instruction=j.instruction, role=j.role)
            if arm == "blind":
                packet.pop("failure", None)
            x = await prompt(meter, task, packet)
            child = grade(task, feedback, actor, x)
            out.append(child)
            meter.calls[-1].update(
                actor=actor, parent=parent, role=j.role, level=r.level[parent] + 1
            )
            feedback.search.trace.append({"kind": "delivery", "actor": actor})
            for key, card in packet.get("possible_issues", {}).items():
                if key in {"peer_evidence", "parent_evidence"}:
                    feedback.search.trace.append(
                        {
                            "kind": "exchange-input",
                            "actor": actor,
                            "edge": key,
                            "source": card["actor"],
                        }
                    )
            if (
                mode == "auto"
                and feedback.compare(initial, child)
                in {
                    "more_checks",
                    "fewer_failures",
                }
                and (
                    feedback.best is None or child.checks > feedback.best_result.checks
                )
            ):
                feedback.best, feedback.best_result = child.source, child
        return out

    try:
        return await r.solve(
            initial,
            dispatch,
            capacity=lambda parent: LIMITS["calls"] - len(meter.calls),
        )
    finally:
        events.extend(r.events)


async def branch(client, model, name, arm, root):
    task, _ = build(name)
    meter = Meter(client, model)
    events = []
    answer = winner = None
    prefix_time = 0
    try:
        if arm == "prefix":
            await prompt(meter, task, {})
            meter.calls[-1].update(actor="main", parent=None, level=0)
        elif arm in {"langchain", "deepagents"}:
            async with asyncio.timeout(LIMITS["seconds"]):
                answer = await external(meter, task, arm)
        else:
            meter.calls = root["calls"].copy()
            prefix_time = root["seconds"]
            if root["failure"]:
                meter.failure = "prefix"
            else:
                async with asyncio.timeout(LIMITS["seconds"] - prefix_time):
                    c = await solve(meter, task, arm, events)
                    if c:
                        answer, winner = json.loads(c.source), c.actor
    except Halt:
        pass
    except Exception as e:  # noqa: BLE001 - record a failed trajectory without dropping its pair
        meter.failure = type(e).__name__
    elapsed = round(time.monotonic() - meter.start + prefix_time, 4)
    if elapsed > LIMITS["seconds"]:
        meter.failure = "timeout"
    return {
        "model": model,
        "task": name,
        "arm": arm,
        "calls": meter.calls,
        "events": events,
        "seconds": elapsed,
        "answer": answer,
        "winner": winner,
        "failure": meter.failure,
        "ok": not meter.failure and replay(task, answer),
    }


def save(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    temp.replace(path)


async def main(folder, limit):
    from src.llm.llm import api_key

    plan = freeze(folder)
    sem = asyncio.Semaphore(limit)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=42
    ) as client:

        async def run(m, t, arm, root=None):
            path = folder / f"{m}-{t}-{arm}.json"
            if path.exists():
                old = json.loads(path.read_text())
                if old["plan"] != plan:
                    raise ValueError(path.name)
                return old
            async with sem:
                data = await branch(client, m, t, arm, root)
                save(path, dict(data, plan=plan))
                print(
                    m,
                    t,
                    arm,
                    len(data["calls"]),
                    data["failure"] or data["ok"],
                    flush=True,
                )
                return data

        pairs = [(m, t) for t in SPECS for m in MODELS]
        roots = await asyncio.gather(*(run(m, t, "prefix") for m, t in pairs))
        if not any(not r["failure"] for r in roots):
            raise RuntimeError("No successful API response")
        jobs = [
            (m, t, a, root)
            for (m, t), root in zip(pairs, roots, strict=True)
            for a in ARMS
        ]
        random.Random(7731).shuffle(jobs)
        await asyncio.gather(*(run(*job) for job in jobs))


if __name__ == "__main__":
    os.environ.update(LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "panel")
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    print(freeze(args.out))
    if args.live:
        asyncio.run(main(args.out, args.concurrency))
