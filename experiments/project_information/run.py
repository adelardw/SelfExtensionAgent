"""One fixed budget per task/model/arm, no retries or grading feedback."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from experiments.field_trial.analysis import sign_test
from experiments.field_trial.run import MODELS, Model
from experiments.project_compare.evaluate import validate
from experiments.project_compare.run import COMMON_TOOLS, clean
from experiments.uncertainty.run import run
from experiments.uncertainty.run import settings as previous
from src.coding.harness import Workspace
from src.security.integrity import require_integrity

from .tasks import CASES

core = run.core
BASE = Path(__file__).parent.resolve()
ROOT = BASE / "runs"
ARMS = ("solo", "flat", "previous", "recursive")
SHARDS = 6
PROMPT = """Solve the task in the empty project. Only write the requested files. Use write once per file, with complete source. No placeholders. Use absolute imports for siblings. Run check public after creating all files. If necessary use edit, recheck, then finish. No external actions."""


def settings(arm, model):
    cfg = previous("recursive" if arm in ("previous", "recursive") else arm, model)
    cfg.update(
        bounded_build=False,
        check_receipt=False,
        swarm_project_probes=arm == "recursive",
    )
    return cfg


def jobs():
    for k in range(len(ARMS)):
        for i, name in enumerate(CASES):
            for j, m in enumerate(MODELS):
                yield name, m, ARMS[(i + j + k) % len(ARMS)]


def manifest():
    if not __debug__ or core.inspect()["status"] != "verified":
        raise ValueError("unverified sources")
    return {
        "sources": core.fingerprint(core.source_hashes()),
        "scripts": {
            str(p.relative_to(BASE.parent)): core.fingerprint(p.read_text())
            for p in [
                Path(__file__),
                BASE / "tasks.py",
                BASE.parent / "field_trial/run.py",
                BASE.parent / "project_compare/evaluate.py",
                BASE.parent / "project_compare/run.py",
                BASE.parent / "tool_transfer/run.py",
            ]
        },
        "tasks": {k: core.fingerprint(vars(c)) for k, c in CASES.items()},
        "jobs": list(jobs()),
        "shards": SHARDS,
        "prompt": PROMPT,
        "settings": {m: {a: settings(a, m) for a in ARMS} for m in MODELS},
        "success": "Completed, same budget, public and fresh hidden tests pass. No exclusions, no retries.",
        "criterion": "Strictly positive vs all three baselines per domain and per model and cluster sign test p < 0.05/3 for each. Pilot. Cluster by task summing across models.",
    }


def path(name, m, a):
    return ROOT / f"{name}-{MODELS.index(m)}-{a}.json"


async def grade(c, files, hidden=False):
    require_integrity()
    for p in c.targets:
        other = next((v[:-3] for v in c.targets if v != p), "")
        problem = validate(SimpleNamespace(domain="swe", case=other), files.get(p, ""))
        if problem:
            return {"ok": False, "output": f"{p}: {problem}"}
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        for p in c.targets:
            (root / p).write_text(files[p])
        script = "import sys\nsys.path.insert(0,'.')\n" + c.public + "\n"
        if hidden:
            script += c.independent + "\n"
        (root / "grader.py").write_text(script + "print('FINISHED_TESTS')\n")
        ws = Workspace(root, root / ".sea" / "check", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", "grader.py"], timeout=5, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
        out = clean(r["output"].replace(str(root), "ROOT"))
        ok = r["ok"] and out.strip().endswith("FINISHED_TESTS")
        return {
            "ok": ok,
            "output": out[-900:] or "Test did not finish.",
            "timed_out": bool(r.get("timed_out")),
        }


class Lab(Workspace):
    async def overview(self):
        return {
            "paths": [
                p for p in (*self.case.targets, "public.py") if self.path(p).is_file()
            ],
            "writable": list(self.case.targets),
        }

    def answer(self):
        return {
            p: self.path(p).read_text() if self.path(p).is_file() else ""
            for p in self.case.targets
        }

    async def snapshot_check(self, name, network=False, *, candidate=None):
        if name != "public" or network:
            raise ValueError("Only public is registered")
        files = self.answer()
        if candidate:
            p, text, expected = candidate
            if p not in files or (expected and self.file_digest(p) != expected):
                raise ValueError("Invalid preview")
            files[p] = text
        return await grade(self.case, files)

    async def execute(self, name, args, readonly=False):
        if name not in COMMON_TOOLS or name == "check" and args != {"name": "public"}:
            return {
                "ok": False,
                "output": "Only project tools and check public are available",
            }
        if name in ("write", "edit"):
            edits = args.get("changes", [args])
            if (
                readonly
                or self.owner_id != "main"
                or not isinstance(edits, list)
                or any(
                    not isinstance(e, dict) or e.get("path") not in self.case.targets
                    for e in edits
                )
            ):
                return {"ok": False, "output": "Only main may edit requested files"}
        r = await super().execute(name, args, readonly)
        if isinstance(r.get("output"), str):
            r["output"] = clean(r["output"])
        return r


async def attempt(name, m, a):
    c = CASES[name]
    out = path(name, m, a)
    if out.exists() or out.with_suffix(".started").exists():
        return
    with TemporaryDirectory() as d, core.run_context.request_scope(out.stem, "trial"):
        folder = Path(d).resolve()
        (folder / "public.py").write_text(c.public)
        core.hitl.set_work_mode("auto")
        cfg = settings(a, m)
        model = Model(cfg, asyncio.Semaphore(2))

        def factory(*args):
            ws = Lab(*args)
            ws.case = c
            return ws

        agent = core.CodingHarness(
            folder,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        out.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        try:
            result = await agent.run(c.goal(), reasoning="auto", session_id="solve")
        except Exception as exc:  # noqa: BLE001 - all failures are counted
            error = type(exc).__name__
        ws = getattr(agent, "workspace", None)
        usage = model.usage()
        row = {
            "case": name,
            "arm": a,
            "model": m,
            "domain": c.domain,
            "answer": ws.answer() if ws else {},
            "status": result.get("status", error),
            "seconds": round(monotonic() - start, 3),
            "public": "public" in getattr(ws, "passed", set()),
            "actors": model.admissions,
            "problems": model.problems,
            "events": result.get("swarm_search", []),
            "usage": {
                k: usage[k]
                for k in (
                    "model",
                    "tokens",
                    "tokens_in",
                    "tokens_out",
                    "cost",
                    "calls",
                    "failed_requests",
                    "cost_estimated",
                    "cached_tokens",
                )
            },
        }
        text = json.dumps(row)
        core.guard_text(text)
        if clean(text) != text:
            raise ValueError("Local identifier")
        core.freeze(out, row)
        print(
            out.stem,
            row["status"],
            row["public"],
            usage["calls"],
            row["problems"],
            flush=True,
        )


def within(r):
    u = r["usage"]
    cfg = settings(r["arm"], r["model"])
    return (
        u["model"] == r["model"]
        and 0 <= u["tokens"] <= cfg["max_total_tokens"]
        and 0 <= u["cost"] <= cfg["max_cost_usd"]
        and 0 <= r["seconds"] <= cfg["max_wall_seconds"]
        and 0
        <= u["calls"] + u["failed_requests"]
        <= len(r["actors"])
        <= cfg["orchestration"]["allocation"]["max_model_calls"]
    )


def compare(rows, a):
    outcomes = {(r["case"], r["model"], r["arm"]): int(r["ok"]) for r in rows}
    if set(outcomes) != set(jobs()) or len(rows) != len(outcomes):
        raise ValueError("incomplete assignments")
    effects = {
        (k, m): outcomes[k, m, "recursive"] - outcomes[k, m, a]
        for k in CASES
        for m in MODELS
    }
    cluster = {k: sum(effects[k, m] for m in MODELS) for k in CASES}
    domains = {
        d: sum(cluster[k] for k, c in CASES.items() if c.domain == d)
        for d in sorted({c.domain for c in CASES.values()})
    }
    models = {m: sum(effects[k, m] for k in CASES) for m in MODELS}
    p = sign_test(list(cluster.values()))
    return {
        "wins": list(effects.values()).count(1),
        "losses": list(effects.values()).count(-1),
        "by_task": cluster,
        "domains": domains,
        "models": models,
        "p": p,
        "passes": p < 0.05 / 3 and min(*domains.values(), *models.values()) > 0,
    }


async def score():
    data = [run.read(path(*j)) for j in jobs()]
    rows = []
    for j, r in zip(jobs(), data, strict=True):
        if (r["case"], r["model"], r["arm"]) != j:
            raise ValueError("wrong assignment")
        grade_result = await grade(CASES[j[0]], r["answer"], True)
        valid = within(r)
        ok = valid and r["status"] == "done" and r["public"] and grade_result["ok"]
        rows.append(
            {
                "case": j[0],
                "model": j[1],
                "arm": j[2],
                "within": valid,
                "hidden": grade_result["ok"],
                "timeout": grade_result.get("timed_out", False),
                "ok": ok,
                "hash": core.fingerprint(r),
            }
        )
    comparisons = {a: compare(rows, a) for a in ARMS[:-1]}
    core.freeze(ROOT / "scores.json", {"rows": rows, "comparisons": comparisons})
    print({a: sum(r["ok"] for r in rows if r["arm"] == a) for a in ARMS})
    print(comparisons)


async def main():
    args = sys.argv[1:]
    if args == ["prepare"]:
        ROOT.mkdir(exist_ok=True)
        for c in CASES.values():
            compile(c.public + "\n" + c.independent, "tests", "exec")
        core.freeze(ROOT / "manifest.json", manifest())
        print("Frozen assignments", len(list(jobs())))
        return
    if not (ROOT / "manifest.json").exists():
        raise ValueError("prepare first")
    core.freeze(ROOT / "manifest.json", manifest())
    if args == ["score"]:
        await score()
        return
    if len(args) != 2 or args[1] != "--live":
        raise ValueError("explicit --live required")
    if args[0] == "live":

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.project_information.run",
                str(i),
                "--live",
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(SHARDS)))):
            raise ValueError("incomplete shard")
    elif args[0] in map(str, range(SHARDS)):
        for job in list(jobs())[int(args[0]) :: SHARDS]:
            await attempt(*job)
    else:
        raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
