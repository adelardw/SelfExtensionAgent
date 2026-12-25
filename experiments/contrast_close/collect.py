"""Paired replay in clean workspaces. Only public checks. No provider access."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

from experiments.contrast_repair import run as d

from .policy import HERE, STUDIES, directory, fingerprint, reason, records, require, sha


class Writer(d.Model):
    async def prepare(self, client):
        pass

    async def _request(self, *args, **kwargs):
        raise AssertionError("provider disabled")

    async def __call__(self, messages, schema, effort):
        if not self.first:
            self.extra = True
            raise d.BudgetExceeded("no inference")
        return await super().__call__(messages, schema, effort)


async def session(k, m, source, item, steps):
    start = monotonic_ns()
    s = SimpleNamespace(
        k=k,
        m=m,
        d=item,
        seed=source,
        tests=d.decode(item["tests"]),
        lines=d.examples(k, item),
        actor=None,
        sources={},
        probes=[],
        dry=True,
    )
    cfg = d.config(m, "single")
    cfg.update(
        max_turns=steps,
        swarm_auto_check=True,
        swarm_search="off",
        swarm_policy=None,
        interactive_swarm=False,
        swarm_unified=False,
    )
    engine = Writer(cfg, asyncio.Semaphore(1))
    engine.extra = False
    token = d.STATE.set(s)
    try:
        with (
            tempfile.TemporaryDirectory() as tmp,
            d.base.core.run_context.request_scope(f"{k}-{m}-{steps}", "trial"),
        ):
            folder = Path(tmp).resolve()
            d.base.core.hitl.set_work_mode("auto")
            agent = d.base.core.CodingHarness(
                folder,
                model=engine,
                config=cfg,
                workspace_factory=d.Lab,
                system_prompt=d.PROMPT,
            )
            result = await agent.run(
                "Write solution.py. Only check is public. Finish after verification.",
                reasoning="auto",
                session_id="solve",
            )
            require(
                not engine.extra and not engine.first and not engine.admissions,
                "extra request",
            )
            target = folder / "solution.py"
            require(
                target.is_file()
                and not target.is_symlink()
                and target.read_text() == source,
                "file changed",
            )
            row = {
                "status": result["status"],
                "stop": result["completion"]["state"],
                "live": "public" in agent.workspace.passed,
                "probes": s.probes,
                "digest": fingerprint(source),
            }
    finally:
        d.STATE.reset(token)
    row["elapsed_ns"] = monotonic_ns() - start
    return row


def inputs():
    files = [HERE / p for p in ("policy.py", "collect.py", "protocol.md")]
    for name, panel, _ in STUDIES.values():
        files.extend(
            (
                directory(name) / "seal.json",
                directory(name) / "plan.json",
                directory(panel) / "public.json",
            )
        )
    return {str(p.relative_to(HERE.parent)): sha(p.read_bytes()) for p in files}


async def collect(dest):
    d.score.require_integrity()
    require(not dest.exists(), "choose a new path")
    data = {
        "inputs": inputs(),
        "runtime": d.F(d.base.core.source_hashes()),
        "pairs": {},
    }
    for study, key, arm, r, cfg, item in records():
        if reason(r, cfg) != "eligible":
            continue
        k, m, _ = r["job"]
        pair = {}
        for step in (1, 2):
            pair[str(step)] = await session(k, m, r["sources"][r["final"]], item, step)
        data["pairs"][study + "/" + key] = pair
    require(data["inputs"] == inputs(), "inputs changed")
    with dest.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")
    print(len(data["pairs"]), sha(dest.read_bytes()))


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        for steps in (1, 2):
            print(
                asyncio.run(
                    session(
                        "example",
                        "m3",
                        "def square(x):\n    return x*x\n",
                        {"tests": [[[2], "4"]], "fn": "square"},
                        steps,
                    )
                )
            )
    else:
        asyncio.run(collect(Path(sys.argv[1])))
