"""One-slot matched pilot. No held-out feedback until all final files are frozen."""

import argparse
import asyncio
import json
import shutil
import sys
from collections import Counter
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from experiments.field_trial import held, sources
from experiments.field_trial.run import PROMPT, Lab, Model, core
from experiments.swarm_holdout.run import settings
from src.coding.supervisor import _active
from src.coding.swarm_search import SwarmSearch
from src.coding.workflows import automatic_swarm

from .cases import CASES

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
MODELS = [
    ("qwen/qwen3.5-9b", "primeintellect/bf16"),
    ("ibm-granite/granite-4.2-8b", "coreweave/bf16"),
]
ARMS = ("single", "swarm")
ACTOR = ContextVar("candidate_actor", default="workspace")
F = core.fingerprint


def config(m, arm):
    name, provider = MODELS[m]
    cfg = settings("recursive", name)
    cfg.update(
        provider_only=[provider],
        max_wall_seconds=150,
        timeout_seconds=48,
        max_output_tokens=2304,
        max_turns=9,
        max_total_tokens=64000,
        max_cost_usd=0.009,
        result_memory=False,
        project_tools="off",
        swarm_edge_lattice=True,
        swarm_continual="session",
        max_delegates=1,
        reproduce_first=False,
    )
    cfg["orchestration"].update(
        cloud_slots=1,
        local_slots=1,
        max_depth=3,
        max_nodes=1 if arm == "single" else 7,
        integration_reserve_tokens=16000,
        integration_reserve_usd=0.002,
    )
    cfg["orchestration"]["allocation"].update(max_model_calls=9, integration_calls=4)
    return automatic_swarm(cfg)


def jobs():
    # Counterbalance both the first strategy and first model.
    return [
        [case, m, ARMS[(i + m + k) % 2]]
        for i, case in enumerate(CASES)
        for k in range(2)
        for m in ((i % 2), 1 - (i % 2))
    ]


def manifest():
    if not __debug__ or core.inspect()["status"] != "verified":
        raise RuntimeError("unverified runtime")
    inputs = [
        "field_trial/" + s for s in ("run", "sources", "held", "tasks", "checks")
    ] + [
        "project_compare/run",
        "project_compare/evaluate",
        "project_compare/corrected",
        "swarm_holdout/run",
        "tool_transfer/run",
        "swarm_trials/run",
        "practical/run",
        "swarm_recovery/run",
        "decision_trial/cases",
        "decision_trial/controls",
        "decision_trial/run",
        "decision_trial/score",
    ]
    return {
        "runtime": F(core.source_hashes()),
        "scripts": {s: F((HERE.parent / (s + ".py")).read_text()) for s in inputs},
        "packages": {
            s: version(s) for s in ("numpy", "pandas", "networkx", "pydantic", "httpx")
        },
        "snapshot": {
            c.repo: (sources.SOURCES | held.EXTRA)[c.repo] for c in CASES.values()
        },
        "tasks": {k: F(vars(c)) for k, c in CASES.items()},
        "config": [{arm: config(m, arm) for arm in ARMS} for m in range(2)],
        "order": jobs(),
        "prompt": PROMPT,
        "endpoint": "https://openrouter.ai/api/v1",
        "criterion": "done + live public + independent recheck of final file + within all caps. Treat failures as losses, never retry. Pair by task and model.",
        "secondary": "Any publicly previewed or final file that passes offline, including rejected drafts. Unknown candidates excluded and flagged. Lean has no hidden labels.",
        "comparison": "Frozen model and adaptive tools, vary max_nodes only. Descriptive six-task pilot, not confirmatory. No training or cross-run memory.",
    }


def name_for(case, m, arm):
    return RUNS / f"{case}-{m}-{arm}.json"


def tree_hash(root):
    import hashlib

    return F(
        {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*")
            if p.is_file() and ".sea" not in p.relative_to(root).parts
        }
    )


async def solve(case, m, arm):
    spec = CASES[case]
    path = name_for(case, m, arm)
    if path.exists():
        return
    cfg = config(m, arm)
    candidates = {}
    previews = []
    activity = Counter()
    packets = []
    engine = Model(cfg, asyncio.Semaphore(1))
    original_eval = SwarmSearch.evaluate

    async def evaluate(search, actor, source):
        token = ACTOR.set(actor)
        try:
            return await original_eval(search, actor, source)
        finally:
            ACTOR.reset(token)

    def capture(self, kind, data):
        if kind == "request":
            messages = data["messages"]
            serialized = json.dumps(messages, ensure_ascii=False)
            core.guard_text(serialized)
            if str(Path.home()) in serialized or "/private/var/folders/" in serialized:
                raise RuntimeError("unexpected local context")
            packets.append(
                {
                    "actor": _active.get(),
                    "index": len(packets) + 1,
                    "digest": F(messages),
                    "schema": F(data["schema"]),
                    "parent_evidence": "parent_evidence" in serialized,
                    "peer_evidence": "peer_evidence" in serialized,
                    "payload_bytes": len(serialized.encode()),
                }
            )
        return notify(self, kind, data)

    class Trial(Lab):
        async def preview_candidate(self, name, path, source, *, expected=None):
            key = F(source)
            candidates.setdefault(key, source)
            rec = {
                "candidate": key,
                "actor": ACTOR.get(),
                "after_request": len(packets),
                "ok": None,
            }
            previews.append(rec)
            r = await super().preview_candidate(name, path, source, expected=expected)
            rec["ok"] = bool(r["ok"])
            return r

    from src.coding.supervisor import Supervisor

    notify = Supervisor.model_event
    with TemporaryDirectory() as d, core.run_context.request_scope(path.stem, "trial"):
        tmp = Path(d).resolve()
        folder = tmp / "release"
        runtime = tmp / "checks"
        runtime.mkdir()
        shutil.copytree(sources.tree(spec.repo), folder)
        if spec.public:
            (folder / "public.py").write_text(spec.public)
        target = folder / spec.target
        assert not target.exists() and (folder / spec.reference).is_file()
        initial = tree_hash(folder)
        core.hitl.set_work_mode("auto")

        def factory(*args):
            ws = Trial(*args)
            ws.project = spec
            ws.runtime = runtime
            ws.activity = activity
            return ws

        agent = core.CodingHarness(
            folder,
            model=engine,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        path.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        with (
            patch.object(SwarmSearch, "evaluate", evaluate),
            patch.object(Supervisor, "model_event", capture),
        ):
            try:
                result = await asyncio.wait_for(
                    agent.run(spec.goal(), reasoning="auto", session_id="solve"),
                    cfg["max_wall_seconds"] + 3,
                )
            except Exception as exc:  # noqa: BLE001 - record failure category, never raw request
                error = type(exc).__name__
        elapsed = monotonic() - start
        final = None
        if (
            target.is_file()
            and not target.is_symlink()
            and target.stat().st_size <= 32000
        ):
            source = target.read_text()
            final = F(source)
            candidates[final] = source
        usage = engine.usage()
        events = result.get("swarm_search", [])
        runtime_summary = result.get("swarm_runtime", {})
        row = {
            "case": case,
            "arm": arm,
            "model_index": m,
            "domain": spec.domain,
            "initial": initial,
            "final": final,
            "candidates": candidates,
            "previews": previews,
            "status": result.get("status", error),
            "stop": result.get("completion", {}).get("state", error),
            "public": "public"
            in getattr(getattr(agent, "workspace", None), "passed", set()),
            "seconds": round(elapsed, 4),
            "activity": dict(activity),
            "usage": {
                k: usage[k]
                for k in (
                    "model",
                    "tokens",
                    "tokens_in",
                    "tokens_out",
                    "cost",
                    "cost_estimated",
                    "calls",
                    "cached_tokens",
                    "endpoints_used",
                    "reasoning_tokens",
                    "truncated_outputs",
                    "failed_requests",
                )
            },
            "actors": engine.admissions,
            "problems": engine.problems,
            "peak": engine.parallel,
            "budget": result.get("token_budget", {}),
            "packets": packets,
            "agents": [
                {k: ent.get(k) for k in ("id", "parent", "mode", "depth", "status")}
                for ent in result.get("agents", [])
            ],
            "events": dict(Counter(e["kind"] for e in events)),
            "edges": {
                k: runtime_summary.get(k) for k in ("prepared_edges", "returned_edges")
            },
        }
        core.guard_text(json.dumps(row))
        core.freeze(path, row)
        print(
            path.stem,
            row["status"],
            row["stop"],
            "calls",
            usage["calls"],
            "files",
            len(candidates),
            "seconds",
            round(elapsed, 1),
            "problems",
            engine.problems,
            flush=True,
        )
        if usage["cost"] > 0.009 or engine.parallel > 1:
            raise RuntimeError("execution envelope")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "live", "one"))
    parser.add_argument("--job", type=int)
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    file = HERE / "manifest.json"
    if args.action == "freeze":
        with patch.dict(sources.SOURCES, held.EXTRA):
            for repo in sorted({c.repo for c in CASES.values()}):
                print(repo, sources.prepare(repo), flush=True)
        from .controls import check

        asyncio.run(check())
        core.freeze(file, manifest())
        return
    if json.loads(file.read_text()) != json.loads(json.dumps(manifest())):
        raise RuntimeError("manifest mismatch")
    if args.action == "one":
        if args.job is None or not 0 <= args.job < len(jobs()):
            raise ValueError("unregistered job")
        asyncio.run(solve(*jobs()[args.job]))
        return

    # Each independent trajectory gets its own process. At most one active
    # trajectory per model. The two providers see no shared files or state.
    async def series(m):
        for i, job in enumerate(jobs()):
            if job[1] != m or name_for(*job).exists():
                continue
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.decision_trial.run",
                "one",
                "--job",
                str(i),
            )
            if await process.wait():
                raise RuntimeError("trial failed")
            row = json.loads(name_for(*job).read_text())
            if not row["usage"]["calls"] and not row["final"]:
                raise RuntimeError("provider or harness unavailable")

    async def launch():
        await asyncio.gather(series(0), series(1))

    asyncio.run(launch())


if __name__ == "__main__":
    main()
