"""Diagnostic 2x2 crossover on the first 20 public tasks. Never update either stream."""

import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path

import httpx

from . import stream as s

ROOT = Path(__file__).parent.resolve() / "transport"
PROVIDERS = ("nebius", "siliconflow")
MODES = ("json_schema", "text")
N = 20


async def run():
    seq = s.tasks()[:N]
    ROOT.mkdir(exist_ok=True)
    s.require(s.inspect()["status"] == "verified", "integrity")
    s.freeze(
        ROOT / "manifest.json",
        {
            "trial": s.manifest(seq),
            "providers": list(PROVIDERS),
            "modes": list(MODES),
            "script": s.fingerprint(Path(__file__).read_text()),
            "fixed": "30B, body. No updates, no fallback. First 20, exploratory after seeing failures.",
        },
    )
    live = sys.argv[1:] == ["live", "--live"]
    s.require(live or sys.argv[1:] == ["score"], "live --live or score")
    rows = {}
    metadata = s.OpenRouterModel(dict(s.CFG, model=s.MODELS[1]))
    if live:
        async with httpx.AsyncClient(timeout=30) as client:
            await metadata.prepare(client)
    lane = s.Lane(1, metadata)
    slots = asyncio.Semaphore(3)

    async def request(i, provider, mode):
        path = ROOT / f"{i}-{provider}-{mode}.json"
        async with slots:
            if live and not path.exists():
                # Use isolated subdirectories for receipts, never mix with the trial.
                root = ROOT / provider / mode
                root.mkdir(parents=True, exist_ok=True)
                from importlib.util import module_from_spec, spec_from_file_location

                spec = spec_from_file_location("trial_lane", s.__file__)
                driver = module_from_spec(spec)
                spec.loader.exec_module(driver)
                driver.ROOT = root
                driver.CFG = dict(
                    s.CFG, provider_only=[provider], structured_output=mode
                )
                row = await driver.Lane.request(lane, i, seq[i], "body")
                s.freeze(path, row)
                print(i, provider, mode, row["status"], row["error"], flush=True)
            row = s.read(path)
            s.require(
                row == s.read(ROOT / provider / mode / f"1-{i:04d}-body.json"),
                "receipt",
            )
            s.require(
                row["key"] == seq[i][0] and row["model"] == lane.model, "identity"
            )
            s.require(
                all(k.lower() == provider for k in row["endpoints_used"]), "routing"
            )
            rows[i, provider, mode] = row

    jobs = [(i, p, m) for i in range(N) for p in PROVIDERS for m in MODES]
    random.Random("format-crossover-v1").shuffle(jobs)
    await asyncio.gather(*(request(*j) for j in jobs))
    if live:
        return
    results = {}
    for p in PROVIDERS:
        for m in MODES:
            group = [rows[i, p, m] for i in range(N)]
            grades = [
                await asyncio.to_thread(s.grade, seq[i], row)
                for i, row in enumerate(group)
            ]
            results[p + "-" + m] = {
                "n": N,
                "status": Counter(r["status"] for r in group),
                "line_breaks": sum("\n" in r["source"] for r in group),
                "passed": sum(grades),
                "correct": [i for i, g in enumerate(grades) if g],
                "cost": sum(r["cost"] for r in group),
            }
    s.freeze(ROOT / "report.json", results)
    print(json.dumps(results))


if __name__ == "__main__":
    asyncio.run(run())
