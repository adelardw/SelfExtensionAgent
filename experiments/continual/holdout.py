"""Fresh arithmetic-to-Python holdout, crossed API encodings, one selected output per arm."""

import asyncio
import fcntl
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

import httpx

from src.coding.model import draft_text_transport
from src.harness.continual import WIRE, Profile

from . import stream as s

ROOT = Path(__file__).parent.resolve() / "wire"
N = 100


def tasks():
    used = s.tasks()
    seen = {t["prompt"] for _, t in used}
    rows = s.data.load("gsm")
    order = sorted(
        range(len(rows)),
        key=lambda i: s.hashlib.sha256(f"cross-v1:gsm:{i}".encode()).digest(),
    )[24:]
    random.Random("transport-transfer-v1").shuffle(order)
    out = []
    for i in order:
        t = s.data.public("gsm", rows[i])
        if t["prompt"] in seen or len(t["prompt"].encode()) > 580:
            continue
        seen.add(t["prompt"])
        out.append((f"gsm-{i}", t))
        if len(out) == N:
            return out
    raise ValueError("insufficient holdout")


def select(model, pairs):
    p = Profile(model, "wire")
    decisions = []
    selected = []
    for pair in pairs:
        idx = int(p.prefer_text("py"))
        decisions.append([WIRE[idx], *[s.fingerprint(r) for r in pair]])
        row = pair[idx]
        selected.append((pair[0], row))
        if row["status"] != "unavailable":
            p.observe("py", "body", row["status"])
            p.observe("py", WIRE[idx], row["status"])
    return decisions, selected


async def run(action):
    seq = tasks()
    live = action == "live"
    spec = s.manifest(seq)
    spec.update(
        protocol="One fresh GSM8K stream. Compare default, text and online per task using only selected technical status. Hidden grades afterwards. Shared identical actions. Both potential responses sampled in random order.",
        script=s.fingerprint(Path(__file__).read_text()),
        block=1,
    )
    if action == "prepare":
        s.freeze(ROOT / "manifest.json", spec)
        return
    s.require(s.read(ROOT / "manifest.json") == spec, "drift")

    async def play(index, model):
        meta = None
        if live:
            meta = s.OpenRouterModel(dict(s.CFG, model=model))
            s.require(meta.base == "https://openrouter.ai/api/v1", "provider")
            async with httpx.AsyncClient(timeout=30) as client:
                await meta.prepare(client)
        lane = s.Lane(index, meta)

        async def sample(number):
            i = number % N
            path = ROOT / f"{index}-{number:04d}-body.json"
            if not live:
                s.require(path.exists(), "missing receipt")
            token = draft_text_transport.set(number >= N)
            try:
                row = await lane.request(number, seq[i], "body")
            finally:
                draft_text_transport.reset(token)
            s.require(
                path.with_suffix(".started").exists()
                and 0 <= row["calls"] <= 1
                and 0 <= row["tokens"] <= s.CFG["max_total_tokens"]
                and 0 <= row["cost"] <= s.CFG["max_cost_usd"],
                "budget",
            )
            return number, row

        jobs = list(range(2 * N))
        random.Random(f"wire-v1/{index}").shuffle(jobs)
        rows = {}
        for start in range(0, len(jobs), 20):
            rows.update(
                await asyncio.gather(*(sample(i) for i in jobs[start : start + 20]))
            )
            if live:
                print(index, len(rows), flush=True)
        pairs = [(rows[i], rows[i + N]) for i in range(N)]
        decisions, selected = select(model, pairs)
        path = ROOT / f"decisions-{index}.json"
        if live:
            s.freeze(path, decisions)
        s.require(s.read(path) == decisions, "replay")
        return pairs, selected

    runs = await asyncio.gather(*(play(i, m) for i, m in enumerate(s.MODELS)))
    if live:
        return
    scores = await s.evaluate(seq, [pairs for pairs, _ in runs], action == "score")
    out = {}
    for model, (pairs, selected) in zip(s.MODELS, runs, strict=True):
        stats = s.summary(selected, scores)
        stats["changed"] = sum(a is not b for a, b in selected)
        rows = [r for pair in pairs for r in pair]
        out[model] = {
            "default_vs_online": stats,
            "always_text": s.summary(pairs, scores)["warm"],
            "calls": sum(r["calls"] for r in rows),
            "cost": round(sum(r["cost"] for r in rows), 9),
            "tokens": sum(r["tokens"] for r in rows),
        }
    path = ROOT / "report.json"
    if action == "score":
        s.freeze(path, out)
    s.require(s.read(path) == out, "report")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    s.require(
        sys.argv[1:] in (["prepare"], ["live", "--live"], ["score"], ["report"]),
        "stage",
    )
    with patch.multiple(s, ROOT=ROOT, CFG=dict(s.CFG, structured_output="auto")):
        if sys.argv[1] == "live":
            s.require(s.inspect()["status"] == "verified", "integrity")
            with (ROOT / "live.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                asyncio.run(run("live"))
        else:
            asyncio.run(run(sys.argv[1]))
