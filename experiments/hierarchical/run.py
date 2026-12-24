"""Controlled multi-module recovery. The host replays a broken initial proposal.
All replacement code comes from checked_search, never the controller or oracle.
"""

import ast
import asyncio
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare.run import TrialModel
from experiments.scale30.run import MODELS
from src.coding.budget import budget_for
from src.coding.harness import CodingHarness, Workspace
from src.coding.supervisor import _active
from src.harness.recovery import fingerprint
from src.runtime import hitl, run_context
from src.security.integrity import require_integrity, source_hashes
from src.security.sensitive import guard_text

from .transfer_tasks import CASES

ROOT = Path(__file__).parent.resolve() / "transfer"
ARMS = ("silent", "local", "shared")
LIMIT = 25


def config(c, model, arm):
    *parts, end = c["modules"]
    steps = {k: {"outputs": [k + ".py"]} for k in c["modules"]}
    steps[end]["inputs"] = [k + ".py" for k in parts]
    return {
        "model": model,
        "backend": "openrouter",
        "provider_only": [],
        "max_input_usd_per_million": 0.12,
        "max_output_usd_per_million": 0.30,
        "max_cost_usd": 0.018,
        "max_total_tokens": 96000,
        "cloud_context_tokens": 49152,
        "max_wall_seconds": 320,
        "timeout_seconds": 55,
        "max_output_tokens": 2200,
        "provider_retries": 0,
        "min_request_interval_seconds": 0.8,
        "temperature": 0.2,
        "structured_output": "auto",
        "action_protocol": "json",
        "max_turns": LIMIT,
        "planning": "adaptive",
        "bounded_build": True,
        "stall_turns": 12,
        "max_failed_checks": 10,
        "learn": False,
        "allow_web": False,
        "project_tools": "off",
        "required_checks": list(c["modules"]),
        "checks": {k: ["suite", k] for k in c["modules"]},
        "swarm_steps": steps,
        "swarm_search": "adaptive",
        "swarm_policy": "recursive",
        "swarm_continual": "session",
        "swarm_memory": "session",
        "swarm_collective": "send",
        "swarm_hierarchy": "shared" if arm == "shared" else "local",
        "swarm_edge_mask": 0 if arm == "silent" else 3,
        "max_delegates": 4,
        "orchestration": {
            "enabled": True,
            "local_slots": 1,
            "cloud_slots": 1,
            "max_nodes": 14,
            "max_depth": 3,
            "max_branches": 2,
            "decision": {"max_calls": 0},
            "integration_reserve_tokens": 16000,
            "integration_reserve_usd": 0.003,
            "allocation": {
                "enabled": True,
                "max_model_calls": LIMIT,
                "integration_calls": 4,
                "consult_after": 0,
            },
        },
    }


def jobs():
    for i, slug in enumerate(CASES):
        for j in range(len(MODELS)):
            for k in range(len(ARMS)):
                yield slug, j, ARMS[(i + j + k) % len(ARMS)]


def manifest():
    require_integrity()
    return {
        "version": fingerprint(source_hashes()),
        "script": fingerprint(Path(__file__).read_text()),
        "tasks": fingerprint(CASES),
        "order": list(jobs()),
        "configs": [config(CASES[k], MODELS[m], a) for k, m, a in jobs()],
        "protocol": "Compare shared vs local and no optional H/V. All arms get the same four seeded drafts. "
        "Owner replays writes, local checks and final rechecks. No generated owner turns. "
        "Count every attempt. Endpoint = done + all live checks + hidden verification within caps. "
        "Exploratory synthetic fixtures, one block per model, no inference across domains.",
    }


def store(path, value):
    with path.open("x") as out:
        json.dump(value, out, sort_keys=True, indent=2)


def validate(source, allowed):
    if not source or len(source.encode()) > 16000:
        return False
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    if not all(
        isinstance(n, (ast.FunctionDef, ast.ImportFrom, ast.Import)) for n in tree.body
    ):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (
            node.level or node.module not in allowed
        ):
            return False
        if isinstance(node, ast.Import) and any(
            a.name not in allowed for a in node.names
        ):
            return False
        if isinstance(node, ast.Name) and node.id in {
            "eval",
            "exec",
            "open",
            "compile",
            "__import__",
            "globals",
            "locals",
            "getattr",
            "exit",
            "quit",
            "input",
            "breakpoint",
            "__builtins__",
        }:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


async def grade(c, files, name=None):
    names = list(c["modules"])
    selected = names if name in (None, names[-1]) else [name]
    with TemporaryDirectory() as d:
        folder = Path(d).resolve()
        for key in selected:
            src = files.get(key, "")
            allowed = {"math", "collections", "itertools", "functools", "fractions"}
            if key == names[-1]:
                allowed.update(names[:-1])
            if not validate(src, allowed):
                return {"ok": False, "output": "Invalid module " + key, "exit_code": 1}
            (folder / (key + ".py")).write_text(src)
        ws = Workspace(folder, folder / ".sea/check", {})
        try:
            tests = [c["hidden"]] if name is None else c["modules"][name]
            outcomes = {}
            for i, code in enumerate(tests):
                (folder / "grader.py").write_text(
                    "import sys\nsys.path.insert(0,'.')\n"
                    + code
                    + "\nprint('FINISHED_TESTS')\n"
                )
                row = await ws.command(
                    [sys.executable, "-I", "-B", "grader.py"],
                    timeout=6,
                    clean_room=True,
                )
                if (
                    any(row.get(k) for k in ("timed_out", "denied", "truncated"))
                    or row.get("exit_code") == -1
                ):
                    return {"ok": False, "output": "unavailable", "exit_code": -1}
                outcomes[str(i)] = bool(
                    row["ok"] and row["output"].strip() == "FINISHED_TESTS"
                )
            ok = all(outcomes.values())
            return {
                "ok": ok,
                "exit_code": 0 if ok else 1,
                "case_outcomes": outcomes,
                "output": "pass"
                if ok
                else "AssertionError "
                + " ".join(tests[int(i)] for i, v in outcomes.items() if not v),
            }
        finally:
            ws._scratch.cleanup()


class Lab(Workspace):
    def answer(self):
        return {
            k: self.path(k + ".py").read_text()
            for k in self.case["modules"]
            if self.path(k + ".py").is_file()
        }

    async def preview_candidate(self, name, path, source, *, expected=None):
        if name not in self.case["modules"] or path != name + ".py" or expected:
            raise ValueError("outside declared target")
        return await grade(self.case, {**self.answer(), name: source}, name)

    async def snapshot_check(self, name, network=False):
        if network or name not in self.case["modules"]:
            raise ValueError("outside suite")
        return await grade(self.case, self.answer(), name)

    async def execute(self, name, args, readonly=False):
        if (
            self.owner_id != "main"
            or name not in ("write", "check")
            or name == "write"
            and args.get("path") not in {k + ".py" for k in self.case["modules"]}
        ):
            return {"ok": False, "output": "Unavailable"}
        return await super().execute(name, args, readonly)


class Replay(TrialModel):
    def __init__(self, cfg, c):
        super().__init__(cfg, asyncio.Semaphore(1))
        self.steps = []
        for k, src in c["seeds"].items():
            self.steps.extend(
                [("write", {"path": k + ".py", "content": src}), ("check", {"name": k})]
            )
        self.steps += [("check", {"name": k}) for k in c["modules"]]
        self.driver_calls = 0

    async def __call__(self, messages, schema, effort):
        if _active.get() != "main":
            return await super().__call__(messages, schema, effort)
        # Charge a call slot even for a deterministic owner step.
        with budget_for(self).reserve(100) as reservation:
            reservation.sent = True
        self.driver_calls += 1
        if not self.steps:
            return schema.model_validate(
                {"action": "finish", "summary": "Finished staged checks"}
            )
        name, args = self.steps.pop(0)
        return schema.model_validate({"action": "tool", "tool": name, "args": args})

    async def _request(self, messages, schema, effort, *, output_cap=None):
        guard_text(json.dumps(messages))
        if _active.get() == "main" or len(self.admissions) >= LIMIT:
            raise ValueError("Unexpected call")
        return await super()._request(messages, schema, effort, output_cap=output_cap)


def path(job):
    return ROOT / ("-".join(map(str, job)) + ".json")


async def attempt(job, dry=False):
    slug, index, arm = job
    c = CASES[slug]
    cfg = config(c, MODELS[index], arm)
    model = Replay(cfg, c)
    if dry:

        async def fake(messages, schema, *args, **kwargs):
            key = json.loads(messages[-1]["content"])["target"][:-3]
            src = c["oracle"][key]
            if "lines" in schema.model_fields:
                return schema(lines=src.splitlines())
            return schema(content=src)

        model._request = fake
    hitl.set_work_mode("auto")
    with (
        TemporaryDirectory() as d,
        run_context.request_scope(path(job).stem, "transfer"),
    ):

        def new(*args):
            ws = Lab(*args)
            ws.case = c
            return ws

        engine = CodingHarness(
            Path(d).resolve(),
            model=model,
            config=cfg,
            workspace_factory=new,
            system_prompt="Implement each target. Only checked module proposals. No tools or external actions by workers.",
        )
        result = {}
        error = ""
        if not dry:
            path(job).with_suffix(".started").touch(exist_ok=False)
        start = time.monotonic()
        try:
            result = await engine.run(c["task"], session_id="solve")
        except Exception as exc:
            if dry:
                raise
            error = type(exc).__name__
        usage = model.usage()
        data = {
            "job": job,
            "answer": engine.workspace.answer(),
            "status": result.get("status"),
            "stop": result.get("stop_reason"),
            "error": error,
            "seconds": time.monotonic() - start,
            "owner": model.driver_calls,
            "admitted": len(model.admissions),
            "issues": model.problems,
            "events": result.get("swarm_search", []),
            "usage": {
                k: usage[k]
                for k in (
                    "model",
                    "cost",
                    "tokens",
                    "calls",
                    "failed_requests",
                    "cost_estimated",
                )
            },
        }
        if not dry:
            store(path(job), data)
        print(
            job,
            data["status"],
            data["stop"],
            error,
            model.driver_calls,
            len(model.admissions),
            [e["hints"] for e in data["events"] if e["kind"] == "hierarchy-stage"],
            flush=True,
        )
        return data


async def main(args):
    spec = manifest()
    if args == ["prepare"]:
        for name, c in CASES.items():
            for k in [*c["modules"], None]:
                assert (await grade(c, c["oracle"], k))["ok"]
                faulty = c["seeds"] if k is None else {**c["oracle"], k: c["seeds"][k]}
                assert not (await grade(c, faulty, k))["ok"]
            d = await attempt((name, 0, "shared"), True)
            assert d["status"] == "done" and (await grade(c, d["answer"]))["ok"]
            assert sum(e["kind"] == "hierarchy-stage" for e in d["events"]) == 4
        ROOT.mkdir(exist_ok=True)
        store(ROOT / "manifest.json", spec)
        return
    if json.loads((ROOT / "manifest.json").read_text()) != json.loads(json.dumps(spec)):
        raise ValueError("Drift")
    if args == ["live", "--live"]:
        slots = asyncio.Semaphore(3)

        async def run(job):
            async with slots:
                if not path(job).exists():
                    await attempt(job)

        await asyncio.gather(*(run(job) for job in jobs()))
    elif args == ["score"]:
        rows = []
        for job in jobs():
            d = json.loads(path(job).read_text())
            assert d["job"] == list(job) and path(job).with_suffix(".started").exists()
            u = d["usage"]
            assert u["model"] == MODELS[job[1]]
            hidden = await grade(CASES[job[0]], d["answer"])
            if hidden["exit_code"] < 0:
                raise ValueError("Hidden check unavailable")
            valid = (
                u["tokens"] <= 96000
                and u["cost"] <= 0.018
                and d["admitted"] + d["owner"] <= LIMIT
                and d["seconds"] <= 320
            )
            rows.append(
                {
                    "job": job,
                    "receipt": fingerprint(d),
                    "hidden": hidden["ok"],
                    "within": valid,
                    "ok": bool(
                        hidden["ok"]
                        and d["status"] == "done"
                        and valid
                        and not d["error"]
                    ),
                }
            )
        store(ROOT / "scores.json", rows)
    else:
        raise ValueError("prepare | live --live | score")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    asyncio.run(main(sys.argv[1:]))
