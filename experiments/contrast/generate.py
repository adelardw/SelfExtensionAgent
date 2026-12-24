"""One fixed budget, immutable reservations, no generated code execution."""

import argparse
import ast
import asyncio
import hashlib
import json
import random
import warnings
from pathlib import Path

from experiments.external_plus.cases import SOURCES, records

HERE = Path(__file__).resolve().parent
MODELS = ("q9", "m3")
PROMPTS = (
    "Implement the simplest correct algorithm.",
    "Design from boundary cases and check invariants before implementing.",
    "Derive a robust solution independently, checking definitions and counterexamples.",
)
SYSTEM = """Implement the specified function in Python 3.13 with the standard library. Call submit exactly once with the complete Python module including the function definition. No examples, tests, I/O, markdown, or commentary. Match the precise contract."""
TOOL = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": "Submit Python source.",
        "parameters": {
            "type": "object",
            "properties": {"source": {"type": "string"}},
            "required": ["source"],
            "additionalProperties": False,
        },
    },
}
LIMITS = {"calls": 1, "output": 900, "tokens": 7500, "usd": 0.0015, "seconds": 45}
MAX_REQUESTS = 432


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def split(r):
    seen = set(map(repr, r["base_input"]))
    extra = []
    for x in r["plus_input"]:
        if repr(x) not in seen:
            extra.append(x)
            seen.add(repr(x))
    return r["base_input"] + extra[:12], extra[12:]


def cases():
    excluded = set(json.loads((HERE / "exclude.json").read_text()))
    preflight = json.loads((HERE / "preflight.json").read_text())
    excluded.update(
        k.replace("_", "/")
        for k, v in preflight.items()
        if v["control"] != ["ok", "ok"]
    )
    chosen = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for corpus in SOURCES:
            pool = []
            for r in records(corpus):
                if (
                    r["task_id"] in excluded
                    or r["atol"]
                    or len(r["base_input"]) < 3
                    or len(r["plus_input"]) < 50
                    or len(r["prompt"]) > 1300
                    or len(split(r)[1]) < 18
                ):
                    continue
                try:
                    tree = ast.parse(r["prompt"] + r["canonical_solution"])
                except SyntaxError:
                    continue
                if sum(isinstance(n, ast.FunctionDef) for n in tree.body) == 1:
                    pool.append(r)
            for r in sorted(
                pool, key=lambda r: (-len(r["canonical_solution"]), r["task_id"])
            )[:36]:
                chosen[r["task_id"].replace("/", "_")] = r
    return chosen


def message(r, role):
    return [
        {"role": "system", "content": SYSTEM + " " + PROMPTS[role]},
        {
            "role": "user",
            "content": json.dumps({"spec": r["prompt"], "function": r["entry_point"]}),
        },
    ]


def plan():
    from experiments.swarm_validation import cloud

    jobs = [(k, m) for k in cases() for m in MODELS]
    random.Random(147119).shuffle(jobs)
    if 3 * len(jobs) > MAX_REQUESTS:
        raise ValueError("cap")
    return json.loads(
        json.dumps(
            {
                "jobs": jobs,
                "limits": LIMITS,
                "models": cloud.MODELS,
                "sources": SOURCES,
                "files": {
                    p.name: sha(p.read_bytes())
                    for p in (
                        Path(__file__),
                        Path(cloud.__file__),
                        HERE / "exclude.json",
                        HERE / "preflight.json",
                        HERE / "protocol.md",
                        HERE / "select_bank.py",
                        HERE / "score.py",
                    )
                },
            }
        )
    )


async def live():
    import httpx
    from experiments.swarm_validation import cloud
    from src.llm.llm import api_key
    from src.security.integrity import require_integrity

    require_integrity()
    design = plan()
    if design != json.loads((HERE / "plan.json").read_text()):
        raise RuntimeError("changed plan")
    token = api_key()
    if not token or not token.startswith("sk-or-"):
        raise RuntimeError("OpenRouter key required")
    root = HERE / "bank"
    root.mkdir(exist_ok=True)
    cloud.LIMITS.update(LIMITS)
    queue = asyncio.Queue()
    for k, m in design["jobs"]:
        queue.put_nowait((k, m))
    stop = asyncio.Event()
    dataset = cases()

    async def worker(client):
        while not queue.empty() and not stop.is_set():
            k, m = queue.get_nowait()
            for role in range(3):
                name = f"{k}-{m}-{role}"
                dest = root / (name + ".json")
                if dest.exists():
                    continue
                if stop.is_set():
                    return
                if (
                    len(list(root.glob("*.json"))) + len(list(root.glob("*.pending")))
                    >= MAX_REQUESTS
                ):
                    raise RuntimeError("cap")
                pending = dest.with_suffix(".pending")
                pending.touch(exist_ok=False)
                meter = cloud.Meter(client, m)
                msg = message(dataset[k], role)
                source = ""
                try:
                    async with asyncio.timeout(LIMITS["seconds"]):
                        reply = await meter.ask(msg, [TOOL])
                    req = reply.tool_calls
                    if len(req) == 1 and req[0]["name"] == "submit":
                        raw = req[0]["args"].get("source")
                        if type(raw) is str and len(raw.encode()) <= 16000:
                            source = raw
                except (cloud.Halt, TimeoutError):
                    stop.set()
                    print("stop", name, meter.failure or "timeout", flush=True)
                usage = meter.calls[0] if meter.calls else {"status": meter.failure}
                usage.pop("starts", None)
                write(
                    dest,
                    {
                        "task": k,
                        "model": m,
                        "role": role,
                        "request": sha(json.dumps(msg).encode()),
                        "usage": usage,
                        "source": source,
                    },
                )
                pending.unlink()
            if queue.qsize() % 12 == 0:
                print("banks remaining", queue.qsize(), flush=True)

    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + token}, trust_env=False, timeout=40
    ) as client:
        await asyncio.gather(*(worker(client) for _ in range(4)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "live"))
    if p.parse_args().action == "freeze":
        write(HERE / "plan.json", plan())
    else:
        asyncio.run(live())
