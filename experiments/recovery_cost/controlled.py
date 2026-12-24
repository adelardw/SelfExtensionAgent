"""Repair challenge on a common failed draft per task. Never load hidden outcomes."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from src.coding.budget import budget_for
from src.coding.supervisor import _active

from . import run as pilot
from .run import run

ROOT = Path(__file__).parent.resolve() / "controlled_runs"
# All distinct tasks with a complete draft failing public replay, first by filename.
STARTS = {
    "balance_tree": "balance_tree-2-previous",
    "chunks": "chunks-2-previous",
    "codec": "codec-2-recursive",
    "intervals": "intervals-2-previous",
    "reverse_pairs": "reverse_pairs-2-previous",
}
CASES = {k: pilot.CASES[k] for k in STARTS}


def draft(name):
    row = run.run.read(pilot.ROOT / (STARTS[name] + ".json"))
    files = row["answer"]
    if (
        row["case"] != name
        or set(files) != set(CASES[name].targets)
        or not all(files.values())
    ):
        raise ValueError("incomplete draft")
    return files


async def selection():
    selected = {}
    for path in sorted(pilot.ROOT.glob("*-*.json")):
        row = run.run.read(path)
        case = pilot.CASES[row["case"]]
        files = row["answer"]
        if not row["public"] and all(files.get(p) for p in case.targets):
            grade = await run.grade(case, files)
            if (
                not grade["ok"]
                and not grade.get("timed_out")
                and "AssertionError" in grade["output"]
            ):
                selected.setdefault(row["case"], path.stem)
    if selected != STARTS:
        raise ValueError("draft selection drift")
    return selected


def fixed_model(name):
    files = draft(name)
    paths = CASES[name].targets

    class FixedStart(run.Model):
        written = 0

        async def _request(self, messages, schema, effort, *, output_cap=None):
            if self.written < len(paths) and _active.get() == "main":
                path = paths[self.written]
                result = schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": path, "content": files[path]},
                    }
                )
                with budget_for(self).reserve(0) as reservation:
                    reservation.sent = True
                self.written += 1
                self.admissions.append("fixed-start:" + path)
                return result
            return await super()._request(
                messages, schema, effort, output_cap=output_cap
            )

    return FixedStart


def study():
    stack = pilot.study()
    for name, value in (("CASES", CASES), ("ROOT", ROOT), ("SHARDS", 4)):
        stack.enter_context(patch.object(run, name, value))
    return stack


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["recovery_cost/controlled.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["starts"] = {k: run.core.fingerprint(draft(k)) for k in STARTS}
    frozen["criterion"] = (
        "Diagnostic only. Five selected task clusters. Never pool with fresh starts."
    )
    frozen["preview"] = (
        "Both arms replay one write per target, debiting one slot per write with zero provider spend. Same real providers for every subsequent decision."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            await selection()
            run.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").exists():
            raise ValueError("prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await run.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("explicit --live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.recovery_cost.controlled",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(run.SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: run.SHARDS]:
                with patch.object(run, "Model", fixed_model(job[0])):
                    await run.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
