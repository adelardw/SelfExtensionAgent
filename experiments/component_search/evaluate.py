"""Replay a frozen pool with public selection and separate held-out scoring."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent

from experiments.project_compare import evaluate as ev
from experiments.project_compare.projects import HEADER, Project, digest
from experiments.tool_transfer.run import save
from src.coding.swarm_compose import combine_python
from src.coding.swarm_evidence import crossovers, diagnostic_rank
from src.security.integrity import inspect

from .tasks import TASKS

ROOT = Path(__file__).parent
P = Project("answer", "swe", "", "answer.py", "public.py")
ARMS = ("whole", "single", "adaptive")
HELPER = """
def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError
"""


def drafts(case):
    result = []
    for i in range(4):
        row = json.loads((ROOT / "pool" / f"{case}-{i}.json").read_bytes())
        if (
            row["case"] != case
            or row["role"] != i
            or row["sha"] != digest(row["source"].encode())
        ):
            raise ValueError("Pool mismatch")
        result.append(row["source"])
    return result


async def check(task, source, extra=""):
    if ev.validate(P, source):
        return 0
    script = HEADER + "from answer import " + ",".join(task.tests) + "\n" + HELPER
    for i, test in enumerate(task.tests.values()):
        script += (
            "try:\n"
            + indent(test, "    ")
            + f"\nexcept Exception:\n    print('STOP_{i}')\n    raise SystemExit(1)\n"
        )
    script += extra + "\n"
    compile(script, "suite", "exec")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        (folder / P.target).write_text(source)
        result = await ev.execute(P, folder, script)
    if result["ok"]:
        return len(task.tests)
    return next(
        (
            i
            for i in range(len(task.tests))
            if f"STOP_{i}" in result["output"].splitlines()
        ),
        0,
    )


class Replay:
    def __init__(self, task):
        self.task = task
        self.checks = list(task.tests)
        self.failed = []
        self.passing = []
        self.progress = {}
        self.trace = {}
        self.events = []

    def digest_seen(self, source):
        return digest(source.encode()) in self.trace

    def record(self, kind, **event):
        self.events.append({"kind": kind, **event})

    async def evaluate(self, actor, source):
        if self.digest_seen(source):
            return
        assert len(self.trace) < 12 and not self.passing
        index = await check(self.task, source)
        self.trace[digest(source.encode())] = index
        if index == len(self.checks):
            self.passing.append(source)
        else:
            name = self.checks[index]
            self.failed.append((actor, source, name))
            self.progress[actor] = diagnostic_rank(index, name)

    async def choose(self, case, arm):
        for i, source in enumerate(drafts(case)):
            await self.evaluate(f"d{i}", source)
            if self.passing:
                break
        if not self.passing:
            if arm == "single":
                for i, (_, _, merged) in enumerate(
                    crossovers(
                        [(a, s) for a, s, _ in self.failed], limit=12 - len(self.trace)
                    )
                ):
                    await self.evaluate(f"mix-{i}", merged)
                    if self.passing:
                        break
            if arm == "adaptive":
                await combine_python(self, limit=12 - len(self.trace))
        return {
            "source": next(iter(self.passing), None),
            "trace": list(self.trace.items()),
            "events": self.events,
        }


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != json.loads(json.dumps(obj)):
            raise ValueError("Replay differs from frozen " + path.name)
    else:
        save(path, obj)


async def main(folder, score):
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "selection.json"
    if not score:
        records = {}
        for case, task in TASKS.items():
            records[case] = {arm: await Replay(task).choose(case, arm) for arm in ARMS}
        freeze(file, records)
        return
    records = json.loads(file.read_bytes())
    from .hidden import TESTS

    result = {}
    for case, task in TASKS.items():

        async def passed(source, task=task, case=case):
            return source is not None and await check(task, source, TESTS[case]) == len(
                task.tests
            )

        scores = {"original": [await passed(s) for s in drafts(case)]}
        for arm in ARMS:
            row = records[case][arm]
            scores[arm] = {
                "calls": len(row["trace"]),
                "selected": row["source"] is not None,
                "ok": await passed(row["source"]),
            }
        result[case] = scores
        print(case, sum(scores["original"]), *[tuple(scores[k].values()) for k in ARMS])
    freeze(folder / "scores.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    asyncio.run(main(args.output, args.score))
