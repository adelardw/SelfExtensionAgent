"""Mechanism ablation on identical saved drafts. Charge only additional work."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.field_trial.run import Model
from src.coding.supervisor import _active

from . import confirm
from .run import MODELS, run

CASES = confirm.CASES
ROOT = Path(__file__).parent.resolve() / "formats"
ARMS = ("json", "recursive")


def draft(name, m):
    r = run.run.read(confirm.ROOT / f"{name}-{MODELS.index(m)}-compact.json")
    if (r["case"], r["model"], r["arm"]) != (name, m, "compact") or not r["public"]:
        raise ValueError("missing public draft")
    return r


def settings(a, m):
    return {
        **confirm.settings("recursive", m),
        "swarm_literal_examples": a == "recursive",
    }


def study():
    stack = confirm.study()
    for k, v in (("ROOT", ROOT), ("ARMS", ARMS), ("SHARDS", 4), ("settings", settings)):
        stack.enter_context(patch.object(run, k, v))
    return stack


def manifest():
    frozen = confirm.manifest()
    frozen["scripts"]["external_plus/formats.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen.update(
        block="formats",
        preview="Identical public drafts from compact for both formats. No hidden results read. Fixed owner write/check/finish. Only auxiliary calls billed. Diagnostic, never add to independent n.",
        criterion="Compare usable panels and changes in hidden passes on matched drafts. Only draft format varies. No exclusions.",
        inputs={
            name: [run.core.fingerprint(draft(name, m)) for m in MODELS]
            for name in CASES
        },
    )
    for name in CASES:
        for m in MODELS:
            base = draft(name, m)
            if (
                len(base["actors"]) > 6
                or base["usage"]["tokens"] > 31000
                or base["usage"]["cost"] > 0.004
                or base["seconds"] > 100
            ):
                raise ValueError("insufficient common reserve")
    return frozen


async def attempt(name, m, a):
    baseline = draft(name, m)

    class Replay(Model):
        # The same archived source is submitted once via the standard tool gate.
        # No model can see the evaluation, the other arm, or the owner's messages.
        step = 0

        async def _request(self, messages, schema, effort, *, output_cap=None):
            if _active.get() != "main":
                return await super()._request(
                    messages, schema, effort, output_cap=output_cap
                )
            actions = [
                {
                    "action": "tool",
                    "tool": "write",
                    "args": {
                        "path": "solution.py",
                        "content": baseline["answer"]["solution.py"],
                    },
                },
                {"action": "tool", "tool": "check", "args": {"name": "public"}},
                {
                    "action": "finish",
                    "summary": "Public check only. Additional examples are advisory.",
                },
            ]
            self.step += 1
            if self.step > 3:
                raise RuntimeError("no main retry")
            return schema.model_validate(actions[self.step - 1])

    with patch.object(run, "Model", Replay):
        await run.attempt(name, m, a)


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                compile(c.public + "\n" + c.independent, "tests", "exec")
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
                    "experiments.external_plus.formats",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(run.SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: run.SHARDS]:
                await attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
