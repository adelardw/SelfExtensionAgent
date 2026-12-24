"""Isolated repeat with the same models, tools, caps and scorer. Never re-open initial trials."""

import argparse
import asyncio
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from experiments.field_trial import analysis, controls, held, run, sources
from experiments.field_trial.checks import copy_deps
from experiments.field_trial.run import PROMPT, Lab, Model, core, path_for
from experiments.field_trial.sources import tree

from .controls import CONTROL
from .tasks import CASES

ROOT = Path(__file__).resolve().parent
base = run.settings


def settings(arm, model):
    return {**base(arm, model), "check_receipt": True}


async def trial(name, model_id, arm):
    c = CASES[name]
    path = path_for(name, model_id, arm)
    if path.exists():
        return
    with TemporaryDirectory() as d, core.run_context.request_scope(path.stem, "trial"):
        tmp = Path(d).resolve()
        folder = tmp / "release"
        runtime = tmp / "checks"
        runtime.mkdir()
        if c.domain == "ml":
            copy_deps(runtime)
        shutil.copytree(tree(c.repo), folder)
        if c.public:
            (folder / "public.py").write_text(c.public)
        target = folder / c.target
        assert not target.exists() and (folder / c.reference).is_file()
        core.hitl.set_work_mode("auto")
        cfg = settings(arm, model_id)
        model = Model(cfg, asyncio.Semaphore(2))
        activity = Counter()

        def factory(*args):
            ws = Lab(*args)
            ws.project = c
            ws.runtime = runtime
            ws.activity = activity
            return ws

        agent = core.CodingHarness(
            folder,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        path.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        try:
            result = await agent.run(c.goal(), reasoning="auto", session_id="solve")
        except Exception as exc:  # noqa: BLE001 - record failures without raw prompt text
            error = type(exc).__name__
        usage = model.usage()
        row = {
            "arm": arm,
            "case": name,
            "domain": c.domain,
            "answer": target.read_text() if target.is_file() else "",
            "status": result.get("status", error),
            "receipt": result.get("completion", {}).get("check_receipt", False),
            "stop": result.get("completion", {}).get("state", error),
            "public": "public" in getattr(agent.workspace, "passed", set()),
            "seconds": round(monotonic() - start, 3),
            "activity": dict(activity),
            "usage": {
                k: usage[k]
                for k in [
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
                ]
            },
            "actors": model.admissions,
            "problems": model.problems,
            "events": result.get("swarm_search", []),
        }
        core.guard_text(json.dumps(row))
        core.freeze(path, row)
        print(
            path.stem,
            row["status"],
            row["public"],
            usage["calls"],
            usage["cost"],
            row["problems"],
            flush=True,
        )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["prepare", "score", *map(str, range(3 * len(CASES)))]
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    with (
        patch.dict(sources.SOURCES, held.EXTRA),
        patch.dict(run.CASES, CASES, clear=True),
        patch.object(controls, "CONTROL", CONTROL),
        patch.object(run, "RESULTS", ROOT / "runs"),
        patch.object(analysis, "ROOT", ROOT),
        patch.object(run, "settings", settings),
    ):
        if args.action == "prepare":
            for key in {c.repo for c in CASES.values()}:
                print(key, sources.prepare(key))
            await controls.check()
        spec = run.manifest()
        for name in ("run", "tasks", "controls"):
            spec["scripts"]["pilot_" + name] = core.fingerprint(
                (ROOT / (name + ".py")).read_text()
            )
        for name in ("held", "analysis"):
            spec["scripts"][name] = run.core.fingerprint(
                (run.ROOT / (name + ".py")).read_text()
            )
        if args.action != "prepare" and not (ROOT / "manifest.json").exists():
            parser.error("run prepare first")
        run.core.freeze(ROOT / "manifest.json", spec)
        if args.action == "score":
            with patch.object(analysis, "manifest", lambda: spec):
                await analysis.main()
        elif args.action != "prepare":
            if not args.live:
                parser.error("pass --live for paid calls")
            i, j = divmod(int(args.action), 3)
            for job in list(run.jobs(i))[3 * j : 3 * j + 3]:
                await trial(*job)


if __name__ == "__main__":
    asyncio.run(main())
