"""Separate diagnostic. Tools protocol on the same packages, one 9B block."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from src.coding.swarm_search import collapsed_python

from . import run


class Diagnostic(run.Lab):
    async def execute(self, name, args, readonly=False):
        result = await super().execute(name, args, readonly)
        tag = "ok" if result.get("ok") else "failed"
        file = self.root / self.project.target
        if file.is_file() and name in ("write", "edit", "check"):
            src = file.read_text()
            reason = run.validate(self.project, src)
            if reason:
                tag = (
                    "collapsed"
                    if collapsed_python(src)
                    else "syntax"
                    if "Syntax" in reason
                    else "invalid"
                )
            elif name == "check" and not result.get("ok"):
                output = result.get("output", "")
                tag = (
                    "refuted"
                    if "counterexample" in output
                    else "mismatch"
                    if "Failed example" in output
                    else "execution"
                    if "execution failed" in output
                    else "other"
                )
        self.log.append((name, tag))
        return result


async def main(action):
    folder = run.HERE / "transport"
    folder.mkdir(exist_ok=True)
    jobs = [j for j in run.jobs() if j[1:3] == (0, 0)]
    orig = run.config

    def tools(model, arm):
        return {**orig(model, arm), "action_protocol": "tools"}

    with patch.object(run, "config", tools), patch.object(run, "Lab", Diagnostic):
        spec = run.manifest()
        spec.update(
            script_transport=run.fingerprint(Path(__file__).read_text()),
            jobs=jobs,
            configs=[tools(run.MODELS[m], a) for _, _, m, a in jobs],
        )
        path = folder / "manifest.json"
        if action == "freeze":
            run.save(path, spec)
            return
        assert action == "live" and json.loads(path.read_text()) == json.loads(
            json.dumps(spec)
        )

        async def pair(case, r, m, arm):
            target = folder / f"{case}-{r}-{m}-{arm}.json"
            target.with_suffix(".started").touch(exist_ok=False)
            log = []

            class Trace(Diagnostic):
                pass

            Trace.log = log
            with patch.object(run, "Lab", Trace):
                row = await run.run_one(case, r, m, arm)
            row["actions"] = log
            run.save(target, row)
            print(case, arm, row["solved"], row["experiments"], log)

        for job in jobs:
            await pair(*job)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
