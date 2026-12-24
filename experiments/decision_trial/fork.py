"""Diagnostic repair trial. Replay only the frozen first failed owner draft."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import run
from .run import ARMS, CASES, HERE, F, SwarmSearch, core

ROOT = HERE / "forks"
BASE_CONFIG = run.config


def config(m, arm):
    cfg = BASE_CONFIG(m, arm)
    cfg.update(
        max_wall_seconds=120, max_total_tokens=48000, max_cost_usd=0.007, max_turns=8
    )
    cfg["orchestration"]["allocation"].update(max_model_calls=6, integration_calls=3)
    return cfg


def seeds(m):
    originals = [json.loads(run.name_for(c, m, "single").read_text()) for c in CASES]
    chosen = []
    for r in originals:
        first = next((p for p in r["previews"] if p["actor"] == "main"), None)
        if first and first["ok"] is False:
            key = first["candidate"]
            assert F(r["candidates"][key]) == key
            chosen.append([r["case"], key, r["initial"]])
    return chosen


def plan(m):
    if json.loads((HERE / "manifest.json").read_text()) != json.loads(
        json.dumps(run.manifest())
    ):
        raise ValueError("pilot mismatch")
    chosen = seeds(m)
    return {
        "model": m,
        "parent": F(run.manifest()),
        "script": F(Path(__file__).read_text()),
        "selection": "First publicly failing main draft if the first main draft in single failed. No labels or later edits.",
        "criterion": "Same final acceptance as parent with smaller caps. Include every selected draft, no retries. One shared draft, fresh workspace and budgets. No cross-task memory.",
        "arms": {a: config(m, a) for a in ARMS},
        "seeds": chosen,
        "jobs": [
            [c, m, ARMS[(i + j + m) % 2]]
            for i, (c, _, _) in enumerate(chosen)
            for j in (0, 1)
        ],
    }


async def execute(job, spec, root, dry=False):
    c, m, _a = job
    source = json.loads(run.name_for(c, m, "single").read_text())
    _, key, initial = next(item for item in spec["seeds"] if item[0] == c)
    code = source["candidates"][key]
    assert F(code) == key
    trace = {}
    original = SwarmSearch.select

    class Seeded(run.Model):
        first = True

        async def _request(self, *args, **kwargs):
            # bounded_call bypasses __call__ on auxiliary paths.
            if dry or not trace:
                raise RuntimeError("no provider traffic before replay")
            return await super()._request(*args, **kwargs)

        async def __call__(self, messages, schema, effort):
            if self.first:
                self.first = False
                if run._active.get() != "main":
                    raise RuntimeError("unexpected first actor")
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": CASES[c].target, "content": code},
                    }
                )
            if dry:
                raise RuntimeError("no inference in preflight")
            if not trace:
                raise RuntimeError("missing replay")
            return await super().__call__(messages, schema, effort)

    async def observe(self, task, args, checks, reads, reasoning, **kw):
        if not trace:
            trace.update(
                task=F(task),
                draft=F(args.get("content")),
                path=args.get("path"),
                checks=sorted(checks),
                reads=F(reads),
                reasoning=reasoning,
                revision=self.o.ws.revision,
                budget=self.o.harness.token_budget.packet(),
            )
            if trace["draft"] != key or trace["path"] != CASES[c].target:
                raise RuntimeError("not the frozen draft")
        return await original(self, task, args, checks, reads, reasoning, **kw)

    with (
        patch.object(run, "RUNS", root),
        patch.object(run, "config", config),
        patch.object(run, "Model", Seeded),
        patch.object(SwarmSearch, "select", observe),
    ):
        path = run.name_for(*job)
        if path.exists():
            raise ValueError("duplicate job")
        await run.solve(*job)
        row = json.loads(path.read_text())
        if dry and (row["packets"] or row["usage"]["calls"] or row["usage"]["cost"]):
            raise RuntimeError("preflight used provider")
        if row["initial"] != initial or not trace:
            raise RuntimeError("bad replay " + str(row["events"]))
        preview = next(p for p in row["previews"] if p["actor"] == "main")
        if preview != {
            "actor": "main",
            "after_request": 0,
            "candidate": key,
            "ok": False,
        }:
            raise RuntimeError("failed to reproduce the original failure")
        core.freeze(path.with_suffix(".state.json"), trace)


async def launch(spec):
    for i, job in enumerate(spec["jobs"]):
        c, m, a = job
        if (ROOT / f"{c}-{m}-{a}.state.json").exists():
            continue
        p = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "experiments.decision_trial.fork",
            "one",
            str(m),
            str(i),
        )
        if await p.wait():
            raise RuntimeError("stopped on fork error")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "freeze", "live", "one"))
    parser.add_argument("model", type=int, choices=(0, 1))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    spec = plan(args.model)
    file = ROOT / f"plan-{args.model}.json"
    if args.action == "preflight":
        with TemporaryDirectory() as d:
            for job in spec["jobs"][:2]:
                asyncio.run(execute(job, spec, Path(d), True))
                print(
                    json.loads(
                        next(Path(d).glob(f"*-{job[-1]}.state.json")).read_text()
                    )
                )
        return
    if args.action == "freeze":
        ROOT.mkdir(exist_ok=True)
        core.freeze(file, spec)
        print(spec["jobs"])
        return
    if json.loads(file.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError("unregistered fork")
    if args.action == "one":
        asyncio.run(execute(spec["jobs"][args.index], spec, ROOT))
    else:
        asyncio.run(launch(spec))


if __name__ == "__main__":
    main()
