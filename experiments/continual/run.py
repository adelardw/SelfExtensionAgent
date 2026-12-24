"""Paired release stream. Transfer only the online format observations of the warm arm."""

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.scale30 import run as source
from src.harness.continual import Controller, Profile

from . import tasks

d, r = source.d, source.r
core = r.field.core
MODELS = source.MODELS
ARMS = ("base", "cold", "recursive")
DATA = Path(__file__).parent.resolve() / "trial"


def settings(arm, model):
    cfg = source.settings("recursive", model)
    if arm != "base":
        cfg.update(swarm_continual="session", swarm_edge_lattice=True)
    return cfg


def manifest():
    m = source.manifest()
    m["scripts"]["continual/run.py"] = core.fingerprint(Path(__file__).read_text())
    m["criterion"] = (
        "Paired, exploratory prequential study on 12 new release targets in fixed order. "
        "Base=previous adaptive Swarm, cold=local adaptation, recursive=identical with warm history. "
        "Primary paired warm minus cold final verified delivery, by model and domain. "
        "Only technical events of earlier warm cases enter memory, no labels, feedback text or code. "
        "All failures count. No reruns. One sequence per model, no inference of generality."
    )
    return m


@contextmanager
def study():
    shared = source.source
    with (
        patch.multiple(shared, tasks=tasks, CASES=tasks.CASES, PUBLIC=tasks.PUBLIC),
        source.inputs(),
        patch.multiple(d, DATA=DATA, ARMS=ARMS, settings=settings, manifest=manifest),
        d.study(),
    ):
        yield


def load(path):
    return json.loads(path.read_text())


def scope(model):
    cfg = settings("recursive", model)
    return [
        cfg.get(k)
        for k in (
            "backend",
            "structured_output",
            "action_protocol",
            "provider_only",
            "max_output_tokens",
        )
    ]


def advance(profile, run):
    for e in run["events"]:
        if e["kind"] == "profile-sample":
            profile.observe(e["language"], e["choice"], e["status"])


async def lane(index):
    model = MODELS[index]
    history = Profile(model, scope(model))
    for i in range(len(d.CASES)):
        for job in r.base.jobs(i):
            _name, m, arm = job
            if m != model:
                continue
            path = r.repair.path_for(*job)
            before = list(history.rows) if arm == "recursive" else []

            class Transfer(Controller):
                def __init__(self, search, before=before):
                    super().__init__(search)
                    other = Profile(model, scope(model), before)
                    if self.profile.key != other.key:
                        raise ValueError("model/protocol drift")
                    self.profile = other
                    search.record(
                        "profile-input", n=len(before), digest=core.fingerprint(before)
                    )

            with patch("src.harness.continual.Controller", Transfer):
                await r.repair.live(*job)
            row = load(path)
            if arm == "recursive":
                advance(history, row)


async def main():
    args = sys.argv[1:]
    if args == ["live", "--live"]:
        children = [
            await asyncio.create_subprocess_exec(
                sys.executable,
                "-u",
                "-m",
                "experiments.continual.run",
                str(i),
                "--live",
            )
            for i in range(len(MODELS))
        ]
        if any(await asyncio.gather(*(p.wait() for p in children))):
            raise RuntimeError("incomplete")
        return
    with study():
        path = DATA / "manifest.json"
        if args == ["prepare"]:
            DATA.mkdir(exist_ok=True)
            for name in sorted({c.repo for c in d.CASES.values()}):
                r.sources.prepare(name)
            await r.repair.controls()
            core.freeze(path, manifest())
            return
        if not path.exists():
            raise ValueError("prepare first")
        core.freeze(path, manifest())
        if args == ["score"]:
            await r.repair.score()
        elif args in (["0", "--live"], ["1", "--live"]):
            await lane(int(args[0]))
        else:
            raise ValueError("prepare, live --live or score")


if __name__ == "__main__":
    asyncio.run(main())
