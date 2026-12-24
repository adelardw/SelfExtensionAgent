"""Two fixed blocks, new workspaces. No feedback from independent tests."""

import asyncio
import json
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.discovery.run import config
from experiments.external_plus.cases import SOURCES, example, make_case, records
from experiments.project_compare.run import TrialModel
from experiments.project_information.run import PROMPT, Lab, grade
from src.coding.budget import BudgetExceeded
from src.coding.harness import CodingHarness
from src.harness.recovery import fingerprint
from src.runtime import hitl, run_context
from src.security.integrity import require_integrity, source_hashes

HERE = Path(__file__).parent
OUTPUT = HERE / "runs"
MODELS = ("qwen/qwen3.5-9b", "ibm-granite/granite-4.2-8b")
ARMS = ("base", "direct")
LIMIT = 6
SEED = "compact-owner-01"
PROTOCOL = (
    "Strict public + remaining base and plus equality, registered pass, done and in budget. "
    "Two disjoint blocks of 8 tasks per dataset, all models per task. No retries. "
    "Require strictly positive solved delta by block, model and dataset, "
    "and exact two-sided sign test p<.05 on per-task differences summed over models. "
    "Track false completion, spend, delivery, calls and API errors separately."
)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def settings(m, a):
    cfg = config(MODELS[m], "search")
    cfg.update(
        max_wall_seconds=100,
        timeout_seconds=28,
        max_cost_usd=0.005,
        max_total_tokens=30000,
        max_turns=8,
        max_output_tokens=1900,
        check_receipt=True,
        swarm_direct_build=a == "direct",
        swarm_rebuild=True,
        provider_retries=0,
    )
    cfg["orchestration"].update(
        integration_reserve_tokens=7000, integration_reserve_usd=0.001
    )
    cfg["orchestration"]["allocation"].update(
        max_model_calls=LIMIT, integration_calls=2
    )
    return cfg


def task_pool():
    for name in SOURCES:
        ids = re.findall(
            name[:-4] + r"[_-]?(\d+)",
            " ".join(
                p.name for p in HERE.parent.rglob("*.json") if HERE not in p.parents
            ),
            re.IGNORECASE,
        )
        excluded = set(map(int, ids))
        yield name, excluded


def cases():
    return {r["task_id"].replace("/", "_"): (n, r) for n in SOURCES for r in records(n)}


class PaperLab(Lab):
    async def preview_candidate(self, name, path, source, *, expected=None):
        return await self.snapshot_check(name, candidate=(path, source, expected))


class Model(TrialModel):
    async def _request(self, *args, **kw):
        if len(self.admissions) >= LIMIT:
            raise BudgetExceeded("shared call limit")
        return await super()._request(*args, **kw)


def manifest(selected, excluded, discarded):
    require_integrity()
    pool = cases()
    scripts = [
        Path(__file__),
        *[
            HERE.parent / p
            for p in (
                "discovery/run.py",
                "external_plus/cases.py",
                "project_information/run.py",
                "project_information/tasks.py",
                "project_compare/run.py",
                "project_compare/evaluate.py",
                "hierarchical/run.py",
                "field_trial/analysis.py",
            )
        ],
    ]
    jobs = []
    for i, k in enumerate(selected):
        for m in range(2):
            for a in range(2):
                jobs.append([i // 16, k, m, ARMS[(i + m + a) % 2]])
    return {
        "runtime": fingerprint(source_hashes()),
        "scripts": {
            str(p.relative_to(HERE.parent)): fingerprint(p.read_text()) for p in scripts
        },
        "seed": SEED,
        "datasets": SOURCES,
        "excluded": excluded,
        "discarded": discarded,
        "tasks": {k: fingerprint(vars(make_case(*pool[k]))) for k in selected},
        "protocol": PROTOCOL,
        "jobs": jobs,
        "limit": LIMIT,
        "prompt": PROMPT,
        "settings": [{a: settings(m, a) for a in ARMS} for m in range(2)],
    }


async def freeze():
    if OUTPUT.exists():
        raise ValueError("Create a new trial directory")
    pool = cases()
    excluded = {}
    picked = {}
    discarded = {}
    for n, used in task_pool():
        picked[n] = []
        excluded[n] = sorted(used)
        ordered = sorted(
            (
                k
                for k, (dataset, r) in pool.items()
                if dataset == n
                and int(k.split("_")[1]) not in used
                and not r["atol"]
                and len(r["plus_input"]) >= 50
                and example(r)
            ),
            key=lambda k: fingerprint([SEED, k]),
        )
        for k in ordered:
            _, r = pool[k]
            case = make_case(n, r)
            source = r["prompt"] + r["canonical_solution"]
            if (
                len(case.goal().encode()) > 6000
                or len(case.independent.encode()) > 800000
            ):
                discarded[k] = "size"
                continue
            if not (await grade(case, {"solution.py": source}, True))["ok"]:
                discarded[k] = "reference failed independent evaluator"
                continue
            picked[n].append(k)
            if len(picked[n]) == 16:
                break
        if len(picked[n]) != 16:
            raise ValueError(n)
    selected = [k for pair in zip(*picked.values(), strict=True) for k in pair]
    spec = manifest(selected, excluded, discarded)
    OUTPUT.mkdir()
    save(OUTPUT / "manifest.json", spec)
    print("prepared", len(selected), "reference exclusions", len(discarded))


def frozen():
    spec = load(OUTPUT / "manifest.json")
    if (
        json.loads(
            json.dumps(
                manifest(list(spec["tasks"]), spec["excluded"], spec["discarded"])
            )
        )
        != spec
    ):
        raise ValueError("Trial drift")
    return spec


def path(job):
    return OUTPUT / ("-".join(map(str, job)) + ".json")


async def attempt(job, case):
    block, key, m, a = job
    cfg = settings(m, a)
    out = path(job)
    out.with_suffix(".started").touch(exist_ok=False)
    model = Model(cfg, asyncio.Semaphore(1))
    with TemporaryDirectory() as td, run_context.request_scope(out.stem, "trial"):
        root = Path(td).resolve()
        (root / "public.py").write_text(case.public)
        hitl.set_work_mode("auto")

        def factory(*args):
            ws = PaperLab(*args)
            ws.case = case
            return ws

        agent = CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        start = time.monotonic()
        result = {}
        error = ""
        try:
            result = await agent.run(case.goal(), reasoning="low", session_id="solve")
        except Exception as exc:  # noqa: BLE001 - all assignments count
            error = type(exc).__name__
        elapsed = time.monotonic() - start
        ws = getattr(agent, "workspace", None)
        usage = model.usage()
        row = {
            "job": job,
            "model": model.name,
            "error": error,
            "seconds": elapsed,
            "status": result.get("status", "exception"),
            "reason": result.get("completion", {}).get("state"),
            "registered": bool(ws and "public" in ws.passed),
            "answer": ws.answer() if ws else {},
            "usage": {
                k: usage[k]
                for k in (
                    "calls",
                    "tokens",
                    "cost",
                    "cost_estimated",
                    "failed_requests",
                )
            },
            "admitted": model.admissions,
            "problems": model.problems,
            "peak": model.parallel,
            "events": [e["kind"] for e in result.get("swarm_search", [])],
        }
        save(out, row)
        print(out.stem, row["status"], row["error"], usage["calls"], flush=True)


async def live():
    spec = frozen()
    pool = cases()
    gate = asyncio.Semaphore(6)

    async def submit(job):
        async with gate:
            if not path(job).exists():
                await attempt(job, make_case(*pool[job[1]]))

    for block in (0, 1):
        await asyncio.gather(*(submit(j) for j in spec["jobs"] if j[0] == block))


if __name__ == "__main__":
    asyncio.run({"freeze": freeze, "live": live}[sys.argv[1]]())
