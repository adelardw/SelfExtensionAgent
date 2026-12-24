"""Paired continuations. Invoke as a module. No inference without --live."""

import argparse
import asyncio
import json
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_feedback.followup import fixtures
from experiments.swarm_paper import experiment as pilot
from experiments.swarm_paper import projects as papers
from experiments.swarm_policy import projects as policy
from experiments.swarm_policy.followup import lock
from src.coding.supervisor import _active
from src.coding.swarm_space import configure

ROOT = Path(__file__).resolve().parent
engine = pilot.engine
current = ContextVar("project")
ARMS = ("solo", "feedback", "space")
SOURCES = (
    "swarm_feedback/0-requests-solo",
    "swarm_policy/0-packaging-solo",
    "swarm_policy/0-jinja2-solo",
    "swarm_feedback/0-digits-flat",
    "swarm_policy/0-coast-solo",
    "swarm_policy/1-height-solo",
    "swarm_feedback/0-routing-adaptive",
    "swarm_policy/0-reserve-solo",
    "swarm_paper/0-charge-solo",
)
FILES = {
    s.split("-")[1]: ROOT.parent
    / s.split("/")[0]
    / "runs"
    / (s.split("/")[1] + ".json")
    for s in SOURCES
}


def suite(case):
    return policy if FILES[case].parent.parent.name == "swarm_policy" else papers


def draft(case):
    r = json.loads(FILES[case].read_bytes())
    if (
        r["case"] != case
        or r["public"]
        or not r["source"]
        or r["usage"]["model"] != "qwen/qwen3.5-9b"
        or r["sha"] != digest(r["source"].encode())
    ):
        raise ValueError(case)
    return r["source"]


def config(arm):
    cfg = engine.config("solo" if arm == "solo" else "adaptive")
    cfg.update(
        max_wall_seconds=420, max_total_tokens=42000, max_cost_usd=0.006, max_turns=11
    )
    o = cfg["orchestration"]
    o.update(
        cloud_slots=1, integration_reserve_tokens=14000, integration_reserve_usd=0.002
    )
    o["allocation"].update(max_model_calls=10, integration_calls=5)
    if arm != "solo":
        cfg.update(swarm_policy=arm)
    return configure(cfg) if arm == "space" else cfg


def design():
    if engine.inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    versions = papers.VERSIONS | policy.VERSIONS
    if any(version(k) != v for k, v in versions.items()):
        raise RuntimeError("dependency mismatch")
    projects = {}
    plan = []
    for i, case in enumerate(FILES):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = suite(case).build(root, case)
            projects[case] = {
                "domain": p.domain,
                "inputs": pilot.fingerprint(root),
                "draft": digest(draft(case).encode()),
                "goal": p.goal,
                "target": p.target,
                "reference": p.reference,
            }
            for arm in ARMS[i % 3 :] + ARMS[: i % 3]:
                plan.append([0, case, arm])
    scripts = [
        Path(__file__),
        ROOT / "protocol.md",
        ROOT / "implementation.patch",
        *(Path(x.__file__) for x in (papers, policy, engine, pilot)),
        ROOT.parent / "swarm_mechanisms/projects.py",
        ROOT.parent / "swarm_feedback/followup.py",
        ROOT.parent / "swarm_trials/run.py",
        ROOT.parent / "swarm_policy/followup.py",
        *FILES.values(),
    ]
    return {
        "plan": plan,
        "projects": projects,
        "config": {a: config(a) for a in ARMS},
        "versions": versions,
        "runner": engine.tt.fingerprint(),
        "prompt": engine.PROMPT,
        "harness": digest(json.dumps(engine.source_hashes(), sort_keys=True).encode()),
        "files": {
            str(p.relative_to(ROOT.parent)): digest(p.read_bytes()) for p in scripts
        },
        "cap": 0.162,
    }


class Replay(engine.tt.Model):
    """The pre-fork action is the same archived file in every condition."""

    replayed = False

    async def __call__(self, messages, schema, effort):
        if not self.replayed:
            if _active.get() != "main" or self.admissions:
                raise RuntimeError("invalid fork")
            self.replayed = True
            return schema.model_validate(
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {"path": self.target, "content": self.original},
                }
            )
        return await super().__call__(messages, schema, effort)


class Trial(engine.CodingHarness):
    def __init__(self, root, **kwargs):
        super().__init__(root, **kwargs)
        case, problem = current.get()
        self.model.original = draft(case)
        self.model.target = problem.target

    async def run(self, *args, **kwargs):
        res = await super().run(*args, **kwargs)
        if not self.model.replayed:
            raise RuntimeError("missing fork")
        res.setdefault("swarm_search", []).append(
            {
                "kind": "replay",
                "sha": digest(self.model.original.encode()),
                "checks": self.workspace.count,
                "contexts": res["context_usage"]["actors"],
            }
        )
        return res


# Bind each task through the per-trial workspace. No state shared across concurrent trials.
class Lab(engine.Workspace):
    count = 0

    async def preview_candidate(self, *args, **kwargs):
        self.count += 1
        return await super().preview_candidate(*args, **kwargs)


def build(root, case):
    p = suite(case).build(root, case)
    # engine.trial immediately creates its model and harness before the first await.
    current.set((case, p))
    return p


async def grade(case, source, public):
    return await suite(case).grade(case, source, public)


async def main(live, score):
    with fixtures(), patch.object(engine, "RUNS", ROOT / "runs"):
        spec = design()
        manifest = ROOT / "manifest.json"
        if (live or score) and not manifest.exists():
            raise ValueError("freeze the design first")
        lock(manifest, spec)
        print(digest(manifest.read_bytes()), len(spec["plan"]), flush=True)
        if live:
            engine.RUNS.mkdir(exist_ok=True)
            with (
                patch.multiple(
                    engine, Workspace=Lab, CodingHarness=Trial, build=build, grade=grade
                ),
                patch.object(engine.tt, "Model", Replay),
            ):
                await pilot.generate(spec)
        if live or score:
            rows = pilot.load_rows(spec)
            for r in rows:
                trace = r["trace"]
                tag = trace[-1]
                if (
                    tag["kind"] != "replay"
                    or tag["sha"] != spec["projects"][r["case"]]["draft"]
                ):
                    raise ValueError("wrong starting point")
                if r["arm"] != "solo" and not any(
                    e["kind"] == "preview"
                    and e["actor"] == "main"
                    and e["digest"] == tag["sha"]
                    and not e["ok"]
                    for e in trace
                ):
                    raise ValueError("missing failed preview")
            lock(
                ROOT / "committed.json",
                {
                    p.name: digest(p.read_bytes())
                    for p in (engine.cell(*job) for job in spec["plan"])
                },
            )
        if score:
            scores = []
            for r, job in zip(rows, spec["plan"], strict=True):
                result = await grade(r["case"], r["source"], False)
                scores.append(
                    {
                        "job": job,
                        "sha": r["sha"],
                        "accepted": result["ok"],
                        "passed": result["ok"]
                        and r["public"]
                        and r["status"] == "done",
                        "metrics": result.get("metrics"),
                        "axioms": result.get("axioms"),
                    }
                )
            lock(ROOT / "scores.json", scores)
            for a in ARMS:
                print(a, sum(s["passed"] for s in scores if s["job"][2] == a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    asyncio.run(main(**vars(parser.parse_args())))
