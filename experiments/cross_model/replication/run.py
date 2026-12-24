"""Follow-up. Run exactly one model per process, as in v1."""

import argparse
import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import run as v1
from ..data import FILES, load, public
from .lines import INSTRUCTION, LineDraft

ROOT = Path(__file__).parent
engine = v1.engine
SYSTEM = v1.SYSTEM


def tasks():
    result = {}
    for name in FILES:
        rows = load(name)
        indices = sorted(
            range(len(rows)),
            key=lambda i: hashlib.sha256(f"cross-v1:{name}:{i}".encode()).digest(),
        )[8:14]
        for i in indices:
            result[f"{name}-{i}"] = public(name, rows[i])
    return result


def manifest(dataset):
    v1.manifest(v1.tasks())
    if set(dataset) & set(v1.tasks()):
        raise ValueError("overlap")
    engine.freeze(
        ROOT / "manifest.json",
        {
            "pilot": v1.fingerprint((v1.ROOT / "manifest.json").read_text()),
            "files": {
                f.name: v1.fingerprint(f.read_text())
                for f in [*ROOT.glob("*.py"), ROOT / "protocol.md"]
            },
            "tasks": {k: v1.fingerprint(t) for k, t in dataset.items()},
        },
    )


def original(item, live):
    key, task = item
    msg = [
        {"role": "system", "content": SYSTEM + " " + v1.STYLE["draft"]},
        {
            "role": "user",
            "content": json.dumps(
                {"task": task["prompt"], "entry": task["entry"], "drafts": []},
                sort_keys=True,
            ),
        },
    ]
    ref = v1.fingerprint([v1.fingerprint([engine.CONFIG, key, msg, "low"]), 1])
    asyncio.run(engine.request(msg, "low", ref, live))
    return key, {"selected": 0, "used": [ref]}


def run(model, live):
    if engine.inspect()["status"] != "verified":
        raise RuntimeError("unverified harness")
    dataset = tasks()
    manifest(dataset)
    previous = engine.Draft, engine.CONFIG, engine.CALLS, v1.SYSTEM
    engine.CONFIG = v1.configs()[model]
    expected = json.loads((v1.ROOT / "manifest.json").read_text())["models"][model]
    if engine.CONFIG != expected:
        raise ValueError("configuration mismatch")
    engine.CALLS = ROOT / model
    engine.CALLS.mkdir(exist_ok=True)
    original_request = engine.request

    async def checked_request(*args):
        if engine.CONFIG != expected:
            raise ValueError("wrong request configuration")
        row = await original_request(*args)
        if row["usage"]["model"] != expected["model"]:
            raise ValueError("wrong model receipt")
        return row

    engine.request = checked_request
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            baseline = dict(
                pool.map(lambda item: original(item, live), dataset.items())
            )
            engine.Draft = LineDraft
            v1.SYSTEM = SYSTEM.replace("in content.", "as lines.") + " " + INSTRUCTION
            rows = dict(pool.map(lambda item: v1.trial(item, live), dataset.items()))
        for key, row in rows.items():
            row["original"] = baseline[key]
        engine.freeze(engine.CALLS / "selection.json", rows)
    finally:
        engine.request = original_request
        engine.Draft, engine.CONFIG, engine.CALLS, v1.SYSTEM = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=v1.configs())
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.model, args.live)
