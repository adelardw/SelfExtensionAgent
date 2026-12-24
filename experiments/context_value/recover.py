"""Separate repair after contract audit. Never pool with the comparison."""

import asyncio
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Turn
from src.harness.rebuild import failure_class

from . import trial as tr
from .caller import study
from .contracts import installed, strict, typed_case


async def run(action):
    transfer = action in ("mutation", "negative")
    key = "add" if transfer else "query"
    path = tr.HERE / (
        "recovery.json"
        if action == "verify-old"
        else f"local/{action}.json"
        if transfer
        else "local/recovery.json"
    )
    original = study.ROOT / (
        "add-0-1-caller.json" if transfer else "query-0-0-caller.json"
    )
    code = study.read(original)["code"]
    if transfer:
        # A controlled constructor deletion, and a double fault. No model treatment.
        assert code.count("return type(query)(items)") == 1
        code = code.replace("return type(query)(items)", "return items")
        if action == "negative":
            code = code.replace(
                "items.append((key, primitive_value_to_str(value)))", "pass"
            )
    if action in ("verify", "verify-old"):
        row = study.read(path)
        assert row["parent"] == tr.run.fingerprint(original.read_text())
        assert not (await strict("query", code))["ok"]
        assert row["audit"] == await strict("query", row["code"])
        print(row["audit"])
        return
    assert transfer or action in ("smoke", "local")
    t = typed_case(tr.CASES[key])
    cfg = tr.config(tr.MODELS[0], "silent")
    model = tr.run.TrialModel(cfg, asyncio.Semaphore(1))
    with (
        installed(t),
        TemporaryDirectory() as td,
        tr.token_scope(cfg["max_total_tokens"]) as budget,
    ):
        p = tr.run.project(t.package)
        s = study.setup(Path(td).resolve(), p, t, model, cfg, budget)
        ws = s.o.ws
        try:
            await s.o.prepare(s.task)
            memory = s.experiments.repairs
            args = {"path": p.target, "content": code}
            assert (await ws.execute("write", args))["ok"]
            memory.observe_edit("write", args)
            public = await ws.execute("check", {"name": "public"})
            assert (
                not public["ok"] and failure_class(public) == "return type mismatch"
            ), public.get("exit_code")
            await s.experiments.live(s, "public", public)
            proposal = memory.request(
                s, {"public"}, {p.target: ws.file_digest(p.target)}, s.task, 4
            )
            assert proposal and memory.reasons["public"] == "return type mismatch"
            if action == "smoke":
                print("TypeError")
                return
            turn = await proposal.local(s, Turn)
            if action == "negative":
                assert turn is None and ws.path(p.target).read_text() == code
                assert "public" in memory.local_tried
                print("Double fault rejected, no edit.")
                return
            assert turn is not None
            new = turn.args["new"]
            screened = await proposal.screen(s, turn)
            applied = False
            if screened:
                assert (await ws.execute(turn.tool, turn.args))["ok"]
                result = await ws.execute("check", {"name": "public"})
                final = await s.experiments.live(s, "public", result)
                applied = bool(final["ok"] and not final.get("swarm_disputed"))
            data = {
                "parent": tr.run.fingerprint(original.read_text()),
                "code": new,
                "screened": screened,
                "applied": applied,
                "failure_class": failure_class(public),
                "audit": await strict(key, new),
                "calls": len(model.admissions),
                "model": tr.MODELS[0],
                "tokens": model.usage()["tokens"],
                "cost": model.usage()["cost"],
            }
            assert data["calls"] == 0 and applied and data["audit"]["ok"]
            if path.exists():
                assert study.read(path) == data
            else:
                tr.save(path, data)
            print({k: v for k, v in data.items() if k != "code"})
        finally:
            ws._scratch.cleanup()


if __name__ == "__main__":
    tr.require_integrity()
    tr.hitl.set_work_mode("auto")
    asyncio.run(run(sys.argv[1]))
