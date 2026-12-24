"""Feed failed, recorded artifacts as first drafts to the current harness, offline."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.recursive_swarm.audit.bridge import Recorded

from . import run


class Replay(Recorded):
    async def __call__(self, messages, schema, effort):
        if self.n == 0 and self.case == "penguins":
            assert "training X (n,d)" in messages[0]["content"]
        action = await super().__call__(messages, schema, effort)
        if self.n == 1:
            action.args["path"] = self.target
        elif self.n == 2:
            action.args["name"] = "public"
        else:
            action.summary = "Checked module."
        return action


async def replay(case, path):
    with TemporaryDirectory() as d, run.run_context.request_scope(path.stem, "trial"):
        folder = Path(d).resolve()
        with run.base.fixtures(case):
            project = run.base.suite.build(folder, case)
        run.hitl.set_work_mode("auto")
        draft = json.loads(path.read_bytes())["answer"]
        assert not (await run.base.grade(case, draft, False))["ok"]
        model = Replay(draft)
        model.target, model.case = project.target, case

        def factory(*args):
            ws = run.Lab(*args)
            ws.project = project
            return ws

        agent = run.CodingHarness(
            folder,
            model=model,
            config=run.settings("recursive"),
            workspace_factory=factory,
            system_prompt=run.PROMPT,
        )
        task = (
            run.base.contract(case)["goal"]
            + "\nCreate "
            + project.target
            + " and run check public. Only that file may change. Public tests in public.py."
        )
        result = await agent.run(task, reasoning="auto", session_id="solve")
        target = folder / project.target
        source = target.read_text() if target.is_file() else ""
        grade = await run.base.grade(case, source, False)
        assert (
            result["status"] == "done"
            and "public" in agent.workspace.passed
            and grade["ok"]
        )
        assert model.n == 3 and source != draft
        return {
            "actions": model.n,
            "status": result["status"],
            "checked": grade["ok"],
            "metrics": grade.get("metrics"),
            "answer": source,
            "strategies": [
                e["strategy"]
                for e in result["swarm_search"]
                if e["kind"] == "contract-local"
            ],
        }


async def main():
    if not __debug__ or run.inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    report = {}
    with run.fixtures():
        for case, name in (
            ("penguins", "penguins-recursive.json"),
            ("penguins", "repeat/penguins-recursive.json"),
            ("starlette", "starlette-solo.json"),
        ):
            report[name] = await replay(case, run.ROOT / name)
            print(name, report[name]["strategies"], report[name]["metrics"], flush=True)
    run.freeze(run.ROOT / "replay.json", report)


if __name__ == "__main__":
    asyncio.run(main())
