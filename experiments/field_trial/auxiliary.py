"""Non-benchmark checks of reusable helpers and transport. No judged case is replayed."""

import argparse
import asyncio
import json

from experiments.tool_transfer import run as tt

from .run import MODELS, ROOT, Model, core, settings

FOLDER = ROOT / "auxiliary"


async def tools():
    protocol = tt.manifest(reasoning="auto", suite="index")
    protocol.update(physical_runs=2, cap_usd=0.01)
    core.freeze(FOLDER / "tool-protocol.json", protocol)
    for label in ("seed", "project"):
        await tt.trial(FOLDER, "httpx", label, asyncio.Semaphore(1), protocol)


async def diagnostic(label):
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    class DiagnosticModel(Model):
        async def _request(self, *args, **kwargs):
            def event(kind, data=None):
                if kind == "response":
                    calls = data["tool_calls"]
                    print(
                        "finish",
                        data["finish_reason"],
                        "text length",
                        len(data["content"]),
                        "calls",
                        [c["name"] for c in calls],
                        flush=True,
                    )

            self.on_event = event
            try:
                return await super()._request(*args, **kwargs)
            except ValueError as exc:
                print(type(exc).__name__, str(exc).splitlines()[0][:80], flush=True)
                raise

    class Check(core.lab.ProjectLab):
        async def snapshot_check(self, name, network=False):
            p = self.root / self.project.target
            return {
                "ok": p.exists() and p.read_text().strip() == "READY",
                "output": "Expected text READY",
            }

    with (
        tempfile.TemporaryDirectory() as d,
        core.run_context.request_scope("diagnostic", "trial"),
    ):
        root = Path(d)
        (root / "format.txt").write_text("The release status must be READY.")
        cfg = settings("solo", MODELS[1])
        cfg.update(max_cost_usd=0.003, max_turns=6)
        model = DiagnosticModel(cfg, asyncio.Semaphore(1))

        def factory(*args):
            ws = Check(*args)
            ws.project = SimpleNamespace(target="status.txt")
            return ws

        core.hitl.set_work_mode("auto")
        agent = core.CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=core.PROMPT,
        )
        result = await agent.run(
            "Read the release status from format.txt and write just the uppercase status word to status.txt. Only this file may change. Run check public and finish.",
            reasoning="auto",
            session_id="diagnostic",
        )
        print(result["status"], model.usage()["cost"], flush=True)
        core.freeze(
            FOLDER / (label + ".json"),
            {
                "sources": core.fingerprint(core.source_hashes()),
                "status": result["status"],
                "problems": model.problems,
                "tokens": model.usage()["tokens"],
                "cost": model.usage()["cost"],
            },
        )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["tools", "diagnostic", "validation", "score"]
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if core.inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    FOLDER.mkdir(exist_ok=True)
    if args.action == "score":
        for label in ("seed", "project"):
            r = json.loads((FOLDER / f"httpx-{label}.json").read_text())
            grade = await tt.grade(
                "httpx", r["stage"], r["source"], public=False, suite="index"
            )
            print(
                label,
                r["public"],
                grade["ok"],
                [(x["action"], x["ok"]) for x in r["actions"]],
            )
        return
    if not args.live:
        parser.error("pass --live for paid calls")
    (FOLDER / (args.action + ".started")).touch(exist_ok=False)
    if args.action == "tools":
        await tools()
    else:
        await diagnostic(args.action)


if __name__ == "__main__":
    asyncio.run(main())
