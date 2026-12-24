"""Full CodingHarness on clean projects. One individual process per case, no hidden feedback."""

import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from experiments.project_compare import run as lab
from experiments.swarm_recovery.run import freeze
from experiments.swarm_trials.run import PROMPT, config
from experiments.tool_transfer.run import Model
from src.coding.harness import CodingHarness
from src.harness.recovery import fingerprint
from src.runtime import hitl, run_context
from src.security.integrity import inspect, source_hashes
from src.security.sensitive import guard_text

from .projects import CASES, HELD, base, fixtures

ROOT = Path(__file__).resolve().parent
ARMS = ("solo", "recursive")


def settings(arm):
    cfg = config("solo" if arm == "solo" else "adaptive", "auto")
    cfg.update(
        context_policy="adaptive",
        max_turns=12,
        max_total_tokens=64000,
        max_cost_usd=0.009,
        max_output_tokens=3000,
        max_wall_seconds=320,
        source_prefetch_bytes=3000,
        min_request_interval_seconds=0.8,
        temperature=0.2,
        swarm_memory="off",
    )
    cfg["orchestration"]["allocation"].update(max_model_calls=12, integration_calls=6)
    if arm == "recursive":
        cfg["swarm_policy"] = "recursive"
    return cfg


def spec():
    if (
        not __debug__
        or inspect()["status"] != "verified"
        or any(version(k) != v for k, v in base.VERSIONS.items())
    ):
        raise RuntimeError("integrity or dependencies")
    result = {
        "sources": fingerprint(source_hashes()),
        "script": fingerprint(
            [Path(__file__).read_text(), (ROOT / "projects.py").read_text()]
        ),
        "config": {a: settings(a) for a in ARMS},
        "prompt": PROMPT,
        "tasks": {k: base.contract(k) for k in CASES},
        "order": {
            k: list(ARMS if i % 2 == 0 else reversed(ARMS)) for i, k in enumerate(CASES)
        },
        "success": "done AND public AND independent grade. No retries. Original cases rerun with new seeds and HTTPX call check.",
    }
    freeze(ROOT / "manifest.json", result)
    return result


class Lab(lab.ProjectLab):
    async def preview_candidate(self, name, path, source, *, expected=None):
        if (
            name != "public"
            or path != self.project.target
            or (expected and self.file_digest(path) != expected)
        ):
            raise ValueError("unregistered preview")
        return await base.grade(self.project.case, source, True)

    async def snapshot_check(self, name, network=False):
        if network or name != "public":
            return {"ok": False, "output": "only public"}
        p = self.path(self.project.target)
        return await self.preview_candidate(
            name, self.project.target, p.read_text() if p.is_file() else ""
        )


async def live(case, arm, manifest):
    path = ROOT / f"{case}-{arm}.json"
    if path.exists():
        return
    with TemporaryDirectory() as d, run_context.request_scope(path.stem, "trial"):
        folder = Path(d).resolve()
        with base.fixtures(case):
            project = base.suite.build(folder, case)
        hitl.set_work_mode("auto")
        cfg = settings(arm)
        model = Model(cfg, asyncio.Semaphore(2))

        def factory(*args):
            ws = Lab(*args)
            ws.project = project
            return ws

        agent = CodingHarness(
            folder,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=PROMPT,
        )
        task = (
            manifest["tasks"][case]["goal"]
            + "\nCreate "
            + project.target
            + " and run check public. Only that file may change."
        )
        if project.domain != "math":
            task += " Public tests in public.py."
        path.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        try:
            result = await agent.run(task, reasoning="auto", session_id="solve")
        except Exception as exc:
            error = type(exc).__name__
        target = folder / project.target
        source = target.read_text() if target.is_file() else ""
        usage = model.usage()
        row = {
            "arm": arm,
            "case": case,
            "answer": source,
            "status": result.get("status", error),
            "stop": result.get("completion", {}).get("state", error),
            "public": "public" in getattr(agent.workspace, "passed", set()),
            "seconds": round(monotonic() - start, 2),
            "usage": {
                k: usage[k]
                for k in (
                    "model",
                    "tokens",
                    "cost",
                    "calls",
                    "truncated_outputs",
                    "failed_requests",
                )
            },
            "actors": model.admissions,
            "problems": model.problems,
            "events": result.get("swarm_search", []),
        }
        guard_text(json.dumps(row))
        freeze(path, row)
        print(
            case,
            arm,
            row["status"],
            row["public"],
            row["usage"],
            row["problems"],
            flush=True,
        )


async def score():
    data = []
    for case in CASES:
        for arm in ARMS:
            r = json.loads((ROOT / f"{case}-{arm}.json").read_bytes())
            assert r["case"] == case and r["arm"] == arm
            cfg = settings(arm)
            u = r["usage"]
            assert (
                u["model"] == cfg["model"]
                and u["tokens"] <= cfg["max_total_tokens"]
                and u["cost"] <= cfg["max_cost_usd"]
                and len(r["actors"]) <= 12
            )
            out = await base.grade(case, r["answer"], False)
            ok = bool(out["ok"] and r["status"] == "done" and r["public"])
            data.append(
                {
                    "case": case,
                    "arm": arm,
                    "new": case in HELD,
                    "ok": ok,
                    "artifact": out["ok"],
                    "metrics": out.get("metrics"),
                    "axioms": out.get("axioms"),
                    **u,
                }
            )
            print(case, arm, ok, out["ok"], out.get("metrics"), flush=True)
    freeze(ROOT / "scores.json", data)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=(*CASES, "score", "freeze"))
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with fixtures():
        manifest = spec()
        if args.case == "score":
            await score()
        elif args.live:
            for arm in manifest["order"][args.case]:
                await live(args.case, arm, manifest)


if __name__ == "__main__":
    asyncio.run(main())
