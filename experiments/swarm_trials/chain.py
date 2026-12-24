"""Cross-session composition probe. No reference implementation is provided to any arm."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from experiments.project_compare import evaluate
from experiments.project_compare.projects import HEADER, Project, digest
from experiments.tool_transfer import run as tt
from src.coding.harness import CodingHarness
from src.runtime import hitl, run_context
from src.security.integrity import inspect

from .run import ARMS, PROMPT, base, config, outage

TASKS = (
    Project(
        "spans",
        "swe",
        "Implement fuse(spans) for half-open integer time intervals. "
        "Return a sorted list of disjoint (start, end) tuples representing the union. "
        "Merge touching intervals, ignore empty ones, raise ValueError on reversed bounds. "
        "Do not mutate input. Support iterators.",
        "spans.py",
        "test_union.py",
    ),
    Project(
        "spans",
        "swe",
        "Implement gaps(busy, start, end). Return the sorted list of maximal "
        "free half-open intervals as tuples inside [start, end), subtracting busy intervals "
        "which can extend outside the window. Ignore empty intervals. Reject reversed bounds "
        "with ValueError. Use the existing union function in spans.py on the busy intervals. "
        "Do not reimplement union. Support iterators.",
        "availability.py",
        "test_gaps.py",
    ),
    Project(
        "availability",
        "swe",
        "Implement book(busy, start, end, durations). Given integer half-open "
        "busy intervals, schedule consecutive requests (positive integer durations) in order, "
        "each starting as early as possible inside [start, end) after all previously scheduled "
        "requests. Skip requests that do not fit, recording None without consuming time. "
        "Return a list of (start,end) tuples or None per request. Reject nonpositive durations "
        "with ValueError. Inputs may be iterators. Call the existing free-window function in "
        "availability.py. Do not duplicate its algorithm.",
        "booking.py",
        "test_book.py",
    ),
)
PUBLIC = (
    "from spans import fuse\nassert fuse([(3,6),(0,3),(7,7)]) == [(0,6)]\nassert fuse([])==[]",
    "from availability import gaps\nassert gaps([(3,4),(-5,1),(3,7)],0,9)==[(1,3),(7,9)]\nassert gaps([],0,0)==[]",
    "from booking import book\nassert book([(2,4)],0,8,[3,5,1])==[(4,7),None,(7,8)]\nassert book([],0,2,[2])==[(0,2)]",
)
HIDDEN = (
    """from spans import fuse
s=[(-1,4),(1,3),(-7,0),(6,6),(7,8)]
assert fuse(iter(s))==[(-7,4),(7,8)] and fuse(s)==[(-7,4),(7,8)] and s[0]==(-1,4)
try: fuse([(3,2)])
except ValueError: pass
else: raise AssertionError
""",
    """from availability import gaps
assert gaps(iter([(7,8),(2,5),(5,7),(9,20),(-8,0)]),-1,12)==[(0,2),(8,9)]
assert gaps([(3,3)],-5,4)==[(-5,4)]
try: gaps([(3,2)],0,4)
except ValueError: pass
else: raise AssertionError
""",
    """from booking import book
assert book(iter([(6,7),(0,2),(1,3)]),0,11,iter([5,2,2,2,1]))==[None,(3,5),(7,9),(9,11),None]
assert book([(1,4)],1,4,[2])==[None]
try: book([],0,2,[3,0])
except ValueError: pass
else: raise AssertionError
""",
)
# Probe actual calls to the prior interface. Keep all probes outside the model workspace.
SPY = """from unittest.mock import patch
import {module} as upstream
spy = patch.object(upstream,'{fn}',wraps=upstream.{fn}).start()
"""


async def grade(i, sources, hidden=False):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for p, source in zip(TASKS[: i + 1], sources, strict=True):
            issue = evaluate.validate(p, source)
            if issue:
                return {"ok": False, "output": issue}
            (root / p.target).write_text(source)
        tests = PUBLIC[i]
        if hidden:
            tests += "\n" + HIDDEN[i]
            if i:
                tests = (
                    SPY.format(module=TASKS[i].case, fn=("fuse", "gaps")[i - 1])
                    + tests
                    + "\nassert spy.called"
                )
        return await evaluate.execute(TASKS[i], root, HEADER + tests)


class Lab(base.ProjectLab):
    async def preview_candidate(self, name, path, source):
        if name != "public" or path != self.project.target:
            raise ValueError("Unregistered preview")
        return await grade(self.index, [*self.prefix, source])

    async def snapshot_check(self, name, network=False):
        if name != "public" or network:
            raise ValueError("Unregistered check")
        path = self.path(self.project.target)
        return await self.preview_candidate(
            name, self.project.target, path.read_text() if path.is_file() else ""
        )


def protocol():
    settings = {
        arm: dict(config(arm, "auto"), swarm_memory="project", source_prefetch_bytes=0)
        for arm in ARMS
    }
    return {
        "harness": tt.fingerprint(),
        "script": digest(Path(__file__).read_bytes()),
        "base": digest(Path(__file__).with_name("run.py").read_bytes()),
        "tasks": [p.goal for p in TASKS],
        "prompt": PROMPT,
        "settings": settings,
        "order": ARMS,
        "cap": round(
            sum(cfg["max_cost_usd"] * len(TASKS) for cfg in settings.values()), 4
        ),
    }


async def trial(root, arm, index, prefix, slots):
    project = TASKS[index]
    (root / project.reference).write_text(PUBLIC[index])

    def factory(*args):
        ws = Lab(*args)
        ws.project, ws.prefix, ws.index = project, tuple(prefix), index
        return ws

    cfg = protocol()["settings"][arm]
    model = tt.Model(cfg, slots)
    engine = CodingHarness(
        root, model=model, config=cfg, workspace_factory=factory, system_prompt=PROMPT
    )
    task = (
        project.goal
        + " Public tests in "
        + project.reference
        + ". Create "
        + project.target
        + " and run check public. Only that file may change."
    )
    with run_context.request_scope(f"chain-{arm}-{index}", "trial"):
        hitl.set_work_mode("auto")
        result = await engine.run(task, reasoning="auto", session_id=f"step-{index}")
    path = root / project.target
    source = path.read_text() if path.is_file() else ""
    log = (engine.workspace.directory / "supervisor.jsonl").read_text()
    events = [json.loads(line) for line in log.splitlines()]
    graph = engine.swarm_graph
    return {
        "status": result["status"],
        "public": "public" in engine.workspace.passed,
        "source": source,
        "hash": digest(source.encode()),
        "problems": model.problems,
        "usage": {
            k: v
            for k, v in model.usage().items()
            if k in ("tokens", "cost", "calls", "model", "cost_estimated")
        },
        "delivered": [
            {"agent": e["agent"], "ids": e["receipt"]["swarm_graph"]}
            for e in events
            if e["kind"] == "request" and (e.get("receipt") or {}).get("swarm_graph")
        ],
        "graph": [
            {"id": k[:16], "files": n["outputs"], "needs": [x[:16] for x in n["needs"]]}
            for k, n in graph.valid().items()
        ]
        if graph
        else [],
        "workers": sum(e["kind"] == "branch" for e in result.get("swarm_search", [])),
    }


async def campaign(folder, live):
    spec = protocol()
    if inspect()["status"] != "verified":
        raise ValueError("Check integrity first")
    print("Cap USD", spec["cap"], flush=True)
    if live:
        folder.mkdir(parents=True, exist_ok=False)
        tt.save(folder / "manifest.json", spec)
        slots = asyncio.Semaphore(3)
        for arm in ARMS:
            prefix = []
            with tempfile.TemporaryDirectory() as tmp:
                for i in range(len(TASKS)):
                    row = await trial(Path(tmp).resolve(), arm, i, prefix, slots)
                    tt.save(folder / f"{arm}-{i}.json", row)
                    print(
                        arm,
                        i,
                        row["status"],
                        row["usage"],
                        len(row["graph"]),
                        len(row["delivered"]),
                        flush=True,
                    )
                    if outage(row):
                        raise RuntimeError("Provider issue")
                    if not row["public"] or row["status"] != "done":
                        break
                    prefix.append(row["source"])
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["script"] != spec["script"]:
        raise ValueError("Different evaluation protocol")
    results = {}
    for arm in ARMS:
        prefix = []
        passed = []
        for i in range(len(TASKS)):
            row = json.loads((folder / f"{arm}-{i}.json").read_text())
            if digest(row["source"].encode()) != row["hash"]:
                raise ValueError("Source changed")
            prefix.append(row["source"])
            success = row["public"] and row["status"] == "done"
            passed.append(bool(success and (await grade(i, prefix, True))["ok"]))
            if not success:
                break
        results[arm] = {
            "passed": passed,
            "complete": len(passed) == len(TASKS) and all(passed),
        }
    print(results)
    if live:
        tt.save(folder / "results.json", results)
    elif results != json.loads((folder / "results.json").read_text()):
        raise ValueError("Replay mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(campaign(args.output, args.live))
