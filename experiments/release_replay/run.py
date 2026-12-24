"""One generation, then fork the same failure into serial and recursive repair."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path
from textwrap import dedent, indent
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from experiments.swarm_validation import cloud
from experiments.swarm_validation.run import save
from src.harness.edge_lattice import EdgeLattice
from src.harness.failure_feedback import Feedback
from src.harness.recursive import Candidate, Recursive
from src.security.sensitive import guard_text

from .cases import CASES
from .checks import controls, grade, runtime

HERE = Path(__file__).parent
LIMITS = {"calls": 4, "tokens": 24000, "output": 1250, "usd": 0.005, "seconds": 110}
MODES = ("body", "edit")
ARMS = ("solo", "swarm")
SYSTEM = """Repair this function in Python. Use the repair tool once. Keep the signature and original behavior outside the issue. No imports, calls back to this function, access to installed solutions, test modifications or warning suppression. The public examples alias the target as f. 'raises' is an exception assertion. Use only the listed dependencies. Follow the tool format even for a complete correction."""
STR = {"type": "string"}
INT = {"type": "integer"}


def obj(**props):
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def tool(mode):
    if mode == "body":
        desc = "Return the complete replacement body with no signature or docstring, first line at column zero, future lines relatively indented."
        args = obj(body=STR)
    else:
        desc = "Replace one or more disjoint original line ranges. start and end are inclusive, 1-based. text must keep relative indentation and exclude line numbers. Use only changed lines. To delete use empty text."
        args = obj(edits={"type": "array", "items": obj(start=INT, end=INT, text=STR)})
    return {
        "type": "function",
        "function": {"name": "repair", "description": desc, "parameters": args},
    }


def apply(original, mode, arguments):
    if mode == "body":
        body = arguments.get("body")
        return dedent(body.strip("\n")).rstrip() if type(body) is str else ""
    edits = arguments.get("edits")
    if not isinstance(edits, list) or not 1 <= len(edits) <= 12:
        return ""
    lines = original.splitlines()
    chunks = []
    for e in edits:
        if not isinstance(e, dict):
            return ""
        a, b, s = (e.get(k) for k in ("start", "end", "text"))
        if not (
            type(a) is int
            and type(b) is int
            and type(s) is str
            and 1 <= a <= b <= len(lines)
        ):
            return ""
        chunks.append((a, b, s))
    ceiling = len(lines)
    for a, b, s in sorted(chunks, reverse=True):
        if b > ceiling:
            return ""
        lines[a - 1 : b] = s.splitlines()
        ceiling = a - 1
    return "\n".join(lines)


def prompt(c, mode, packet):
    header, body = c.code()
    if mode == "edit":
        display = (
            header
            + "\nOriginal body, numbered relative to function scope (first statement at indent zero). Always edit these original lines, not a previous draft.\n"
            + "\n".join(f"{i}|{line}" for i, line in enumerate(body.splitlines(), 1))
        )
    else:
        display = header + "\n" + indent(body, "    ")
    report = {
        "issue": c.issue,
        "dependencies": c.imports,
        "original": display,
        "public": c.public,
    }
    if packet:
        report["repair_context"] = packet
    text = json.dumps(report)
    guard_text(text)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    files = (
        [HERE / (k + ".py") for k in ("cases", "snapshots", "checks", "run")]
        + [
            Path("src/harness") / (k + ".py")
            for k in ("failure_feedback", "recursive", "edge_lattice", "evidence_flow")
        ]
        + [Path(cloud.__file__)]
    )
    info = {
        "limits": LIMITS,
        "models": cloud.MODELS,
        "formats": MODES,
        "repairs": ARMS,
        "files": {p.name: sha(p.read_bytes()) for p in files},
        "versions": {
            k: [sha(c.code(f)[1].encode()) for f in [False, True]]
            for k, c in CASES.items()
        },
    }
    data = json.dumps(info, indent=2, sort_keys=True) + "\n"
    path = folder / "plan.json"
    if path.exists() and path.read_text() != data:
        raise ValueError("Plan changed")
    if not path.exists():
        path.write_text(data)
    return sha(data.encode())


def candidate(feedback, row):
    bad = row["bad"]
    passed = set(feedback.search.checks) - set(bad)
    body = row["body"]
    feedback.search.contract_checks[body] = (passed, set(bad))
    return Candidate(
        row["actor"], body, not bad, json.dumps(bad) if bad else "", len(passed)
    )


async def generate(meter, root, c, mode, packet, actor, parent=None, role=None):
    msg = await meter.ask(prompt(c, mode, packet), [tool(mode)])
    req = msg.tool_calls
    args = req[0]["args"] if len(req) == 1 and req[0]["name"] == "repair" else {}
    body = apply(c.code()[1], mode, args)
    guard_text(body)
    bad = (
        await grade(root, c, body)
        if body
        else {str(i): "InvalidToolFormat" for i in range(len(c.public))}
    )
    row = meter.calls[-1]
    row.pop("starts", None)
    row.update(actor=actor, parent=parent, role=role, body=body, bad=bad)
    return row


async def solve(meter, root, c, mode, arm, events):
    feedback = Feedback(
        SimpleNamespace(
            checks=[str(i) for i in range(len(c.public))], contract_checks={}, trace=[]
        )
    )
    initial = candidate(feedback, meter.calls[0])
    if initial.passed:
        return initial
    remaining = LIMITS["calls"] - 1
    if arm == "solo":
        best = initial
        for _ in range(remaining):
            packet = {
                "draft": best.source,
                "failure": best.error,
                "instruction": "Correct this draft and preserve passing checks.",
            }
            row = await generate(meter, root, c, mode, packet, "main")
            new = candidate(feedback, row)
            if new.passed:
                return new
            if new.checks >= best.checks:
                best = new
        return None
    r = Recursive(
        remaining,
        depth=3,
        width=2,
        exchange="auto",
        lattice=EdgeLattice(),
        evidence_flow=True,
    )
    r.feedback = feedback

    async def dispatch(parent, jobs):
        out = []
        for j in jobs:
            if any(x.passed for x in out):
                return out + [None] * (len(jobs) - len(out))
            actor = "w" + str(len(meter.calls))
            packet = dict(j.context, instruction=j.instruction, role=j.role)
            row = await generate(meter, root, c, mode, packet, actor, parent, j.role)
            child = candidate(feedback, row)
            out.append(child)
            feedback.search.trace.append({"kind": "delivery", "actor": actor})
            for key, card in packet.get("possible_issues", {}).items():
                if key in {"parent_evidence", "peer_evidence"}:
                    feedback.search.trace.append(
                        {
                            "kind": "exchange-input",
                            "actor": actor,
                            "edge": key,
                            "source": card["actor"],
                        }
                    )
            if feedback.compare(initial, child) in {
                "more_checks",
                "fewer_failures",
            } and (feedback.best is None or child.checks > feedback.best_result.checks):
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
        events.extend(feedback.search.trace)


async def live(root, folder):
    from src.llm.llm import api_key

    plan = freeze(folder)
    path = folder / "controls.json"
    if not path.is_file():
        save(path, {"plan": plan, "results": await controls(root)})
    elif json.loads(path.read_text())["plan"] != plan:
        raise ValueError("Stale controls")
    lock = asyncio.Semaphore(3)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + api_key()}, trust_env=False, timeout=42
    ) as client:

        async def run(model, k, mode):
            async with lock:
                c = CASES[k]
                tag = f"{model}-{k}-{mode}"
                order = list(ARMS)
                random.Random(tag).shuffle(order)
                prefix = None
                for arm in ["prefix"] + order:
                    path = folder / f"{tag}-{arm}.json"
                    if path.exists():
                        old = json.loads(path.read_text())
                        if old["plan"] != plan:
                            raise ValueError("Stale row")
                        if arm == "prefix":
                            prefix = old
                        continue
                    meter = cloud.Meter(client, model)
                    events = []
                    winner = None
                    start = time.monotonic()
                    spent = 0 if prefix is None else prefix["elapsed"]
                    if prefix:
                        meter.calls.extend(prefix["calls"])
                        meter.failure = prefix["failure"]
                    try:
                        async with asyncio.timeout(max(0, LIMITS["seconds"] - spent)):
                            if not prefix:
                                await generate(meter, root, c, mode, {}, "main")
                            elif not meter.failure:
                                winner = await solve(meter, root, c, mode, arm, events)
                    except cloud.Halt:
                        meter.failure = meter.failure or "capacity"
                    except TimeoutError:
                        meter.failure = "timeout"
                    data = {
                        "plan": plan,
                        "model": model,
                        "task": k,
                        "mode": mode,
                        "arm": arm,
                        "events": events,
                        "calls": meter.calls,
                        "failure": meter.failure,
                        "elapsed": round(time.monotonic() - start + spent, 4),
                        "answer": winner.source if winner else None,
                    }
                    save(path, data)
                    if arm == "prefix":
                        prefix = data
                    if arm == "prefix" or len(meter.calls) > 1:
                        print(
                            tag,
                            arm,
                            len(meter.calls),
                            meter.failure or meter.calls[-1]["bad"],
                            flush=True,
                        )

        jobs = [(m, k, f) for m in cloud.MODELS for k in CASES for f in MODES]
        random.Random(901).shuffle(jobs)
        await asyncio.gather(*(run(*x) for x in jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    with patch.dict(cloud.LIMITS, LIMITS), runtime() as root:
        asyncio.run(live(root, folder))
