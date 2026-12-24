"""Live comparison. The only patch writer is CodingHarness. Scoring is a separate command."""

import argparse
import asyncio
import copy
import json
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare import run as base
from experiments.project_compare.projects import digest
from experiments.swarm_trials import run as legacy
from experiments.tool_transfer import run as tt
from src.coding.harness import CodingHarness
from src.runtime import hitl, run_context
from src.security.integrity import inspect, source_hashes

from .projects import CASES, ROOT, VERSIONS, build, grade

ARMS = ("solo", "flat", "adaptive", "evolved")
RUNS = ROOT / "runs"
PROMPT = legacy.PROMPT


def config(arm):
    cfg = legacy.config("adaptive" if arm == "evolved" else arm, "auto")
    if arm == "evolved":
        cfg["swarm_policy"] = "evolved"
    cfg["min_request_interval_seconds"] = 1.5
    return cfg


def plan():
    for rep in range(2):
        for i, case in enumerate(CASES):
            order = ARMS[i % 4 :] + ARMS[: i % 4]
            for arm in order if not rep else reversed(order):
                yield rep, case, arm


def spec():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    if not all(version(k) == v for k, v in VERSIONS.items()):
        raise RuntimeError("Version mismatch")
    projects = {}
    for case in CASES:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project = build(root, case)
            projects[case] = {
                "domain": project.domain,
                "goal": project.goal,
                "inputs": digest(
                    json.dumps(
                        {
                            str(p.relative_to(root)): digest(p.read_bytes())
                            for p in root.rglob("*")
                            if p.is_file()
                        },
                        sort_keys=True,
                    ).encode()
                ),
            }
    return json.loads(
        json.dumps(
            {
                "projects": projects,
                "plan": list(plan()),
                "prompt": PROMPT,
                "config": {a: config(a) for a in ARMS},
                "versions": VERSIONS,
                "sources": {
                    n: digest((ROOT / n).read_bytes())
                    for n in (
                        "protocol.md",
                        "run.py",
                        "projects.py",
                        "train.py",
                        "training.json",
                    )
                },
                "harness": digest(json.dumps(source_hashes(), sort_keys=True).encode()),
                "runner": tt.fingerprint(),
                "usd_cap": round(len(list(plan())) * config("solo")["max_cost_usd"], 6),
            }
        )
    )


class Workspace(base.ProjectLab):
    async def preview_candidate(self, name, path, source, *, expected=None):
        if name != "public" or path != self.project.target:
            raise ValueError("Unexpected preview")
        if expected is not None and self.file_digest(path) != expected:
            raise ValueError("Stale edit")
        return await grade(self.project.case, source, True)

    async def snapshot_check(self, name, network=False):
        if network or name != "public":
            return {"ok": False, "output": "Only public is registered"}
        p = self.path(self.project.target)
        return await self.preview_candidate(
            name, self.project.target, p.read_text() if p.is_file() else ""
        )


def cell(rep, case, arm):
    return RUNS / f"{rep}-{case}-{arm}.json"


async def trial(job, manifest, slots):
    rep, case, arm = job
    out = cell(*job)
    if out.exists():
        return None
    with TemporaryDirectory() as tmp, run_context.request_scope(out.stem, "trial"):
        root = Path(tmp).resolve()
        p = build(root, case)
        hitl.set_work_mode("auto")
        cfg = copy.deepcopy(manifest["config"][arm])
        model = tt.Model(cfg, slots)

        def factory(*args):
            ws = Workspace(*args)
            ws.project = p
            return ws

        engine = CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        task = (
            p.goal
            + " Source reference: "
            + p.reference
            + ". "
            + ("Public interface tests in public.py. " if p.domain != "math" else "")
            + "Create "
            + p.target
            + " and run check public. Only that file may change."
        )
        out.with_suffix(".started").touch(exist_ok=False)
        start = time.monotonic()
        result, error = {}, ""
        try:
            result = await engine.run(task, reasoning="auto", session_id="solution")
        except Exception as e:
            error = type(e).__name__
        elapsed = round(time.monotonic() - start, 3)
        source = (root / p.target).read_text() if (root / p.target).is_file() else ""
        usage = model.usage()
        events = result.get("swarm_search", [])
        row = {
            "rep": rep,
            "case": case,
            "arm": arm,
            "domain": p.domain,
            "status": result.get("status", "exception"),
            "stop": result.get("completion", {}).get("state", error),
            "public": "public"
            in getattr(getattr(engine, "workspace", None), "passed", set()),
            "source": source,
            "sha": digest(source.encode()),
            "seconds": elapsed,
            "trace": events,
            "problems": model.problems,
            "admitted": len(model.admissions),
            "usage": {
                k: usage[k]
                for k in (
                    "model",
                    "cost",
                    "calls",
                    "tokens",
                    "tokens_in",
                    "tokens_out",
                    "cost_estimated",
                    "cached_tokens",
                    "endpoints_used",
                    "failed_requests",
                    "truncated_outputs",
                )
            },
        }
        tt.save(out, row)
        print(
            out.stem,
            row["status"],
            row["stop"],
            row["public"],
            len(source),
            usage["tokens"],
            usage["cost"],
            row["problems"],
            elapsed,
            flush=True,
        )
        return row


async def run(live, score):
    manifest = spec()
    path = ROOT / "manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("Protocol changed")
    else:
        if live or score:
            raise ValueError("First run in manifest mode")
        tt.save(path, manifest)
    print("cells", len(manifest["plan"]), "cap", manifest["usd_cap"], flush=True)
    if live:
        RUNS.mkdir(exist_ok=True)
        slots = asyncio.Semaphore(2)
        cooldown = 0

        async def batch(jobs):
            nonlocal cooldown
            for job in jobs:
                if cooldown > time.monotonic():
                    await asyncio.sleep(cooldown - time.monotonic())
                row = await trial(job, manifest, slots)
                if not row:
                    continue
                failures = [p[2] for p in row["problems"]]
                if row["status"] == "exception" or any(
                    s in (401, 402, 403, 404) for s in failures
                ):
                    raise RuntimeError("Fatal trial failure")
                if 429 in failures or 503 in failures:
                    cooldown = time.monotonic() + 45

        pending = [j for j in manifest["plan"] if not cell(*j).exists()]
        if pending:
            await batch(pending[:1])
            for rep in range(2):
                todo = [j for j in pending[1:] if j[0] == rep]
                await asyncio.gather(batch(todo[::2]), batch(todo[1::2]))
    if score:
        rows = [json.loads(cell(*j).read_bytes()) for j in manifest["plan"]]
        result = []
        for job, r in zip(manifest["plan"], rows, strict=True):
            assert [r["rep"], r["case"], r["arm"]] == job and r["sha"] == digest(
                r["source"].encode()
            )
            outcome = await grade(r["case"], r["source"], False)
            result.append(
                {
                    "job": job,
                    "accepted": outcome["ok"],
                    "metrics": outcome.get("metrics"),
                    "axioms": outcome.get("axioms"),
                    "passed": bool(
                        outcome["ok"] and r["status"] == "done" and r["public"]
                    ),
                }
            )
            print(job, result[-1]["passed"], flush=True)
        out = ROOT / "scores.json"
        if out.exists():
            assert json.loads(out.read_bytes()) == result
        else:
            tt.save(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.live, args.score))
