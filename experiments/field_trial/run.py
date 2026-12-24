"""One fixed-budget field trial. No evaluator or control outputs enter the agent."""

import argparse
import asyncio
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from experiments.practical import run as core
from src.coding.budget import BudgetExceeded

from .checks import copy_deps, grade
from .sources import ROOT, SOURCES, prepare, tree
from .tasks import CASES

MODELS = (
    "qwen/qwen3.5-9b",
    "ibm-granite/granite-4.2-8b",
    "mistralai/ministral-3b-2512",
)
ARMS = ("solo", "flat", "recursive")
PROMPT = (
    core.PROMPT
    + " Python checks import the new file as solution. Use absolute imports. In Lean supply only tactics for the fixed goal."
)
RESULTS = ROOT / "runs"


def settings(arm, model):
    cfg = core.settings("solo" if arm == "solo" else "recursive")
    if arm == "flat":
        cfg.pop("swarm_policy")
        cfg["swarm_search"] = "flat"
    if model != cfg["model"]:
        cfg["provider_only"] = []
    cfg.update(model=model, swarm_memory="session")
    return cfg


def jobs(i):
    name = list(CASES)[i]
    for j in range(len(MODELS)):
        for k in range(len(ARMS)):
            yield name, MODELS[(i + j) % 3], ARMS[(i + 2 * j + k) % 3]


def path_for(name, model, arm):
    return RESULTS / f"{name}-{MODELS.index(model)}-{arm}.json"


def manifest():
    if not __debug__ or core.inspect()["status"] != "verified":
        raise RuntimeError("unverified sources")
    return {
        "sources": core.fingerprint(core.source_hashes()),
        "releases": SOURCES,
        "scripts": {
            n: core.fingerprint((ROOT / (n + ".py")).read_text())
            for n in ("run", "tasks", "checks", "sources")
        },
        "tasks": {k: core.fingerprint(vars(c)) for k, c in CASES.items()},
        "order": [list(jobs(i)) for i in range(len(CASES))],
        "config": {m: {a: settings(a, m) for a in ARMS} for m in MODELS},
        "prompt": PROMPT,
        "success": "done + passed public + independent grade within calls, tokens, cost and wall. Errors fail, no repeats.",
        "criterion": "Positive against both baselines by model and domain, two-sided exact sign tests clustered by task at 0.025 each. Pilot only.",
    }


class Model(core.Model):
    async def _request(self, messages, schema, effort, *, output_cap=None):
        if len(self.admissions) >= 12:
            raise BudgetExceeded("Shared field call cap")
        return await super()._request(messages, schema, effort, output_cap=output_cap)


class Lab(core.Lab):
    async def overview(self):
        return {
            "paths": [self.project.reference]
            + (["public.py"] if self.project.public else [])
            + sorted(
                p.name
                for p in self.root.iterdir()
                if not p.name.startswith(".") and p.name != "public.py"
            )[:34],
            "writable": [self.project.target],
        }

    async def preview_candidate(self, name, path, source, *, expected=None):
        if (
            name != "public"
            or path != self.project.target
            or (expected and self.file_digest(path) != expected)
        ):
            raise ValueError("unregistered preview")
        self.activity["preview"] += 1
        return await grade(self.project, source, False, self.runtime)

    async def execute(self, name, args, readonly=False):
        result = await super().execute(name, args, readonly)
        self.activity[name if result.get("ok") else "failed_" + name] += 1
        return result


async def run(name, model_id, arm):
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
    parser.add_argument("action", choices=["prepare", *map(str, range(len(CASES)))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        for repo in SOURCES:
            print(repo, prepare(repo))
        RESULTS.mkdir(exist_ok=True)
    elif not args.live or not (ROOT / "manifest.json").exists():
        parser.error("prepare first, then use --live")
    core.freeze(ROOT / "manifest.json", manifest())
    if args.action != "prepare":
        for job in jobs(int(args.action)):
            await run(*job)


if __name__ == "__main__":
    asyncio.run(main())
