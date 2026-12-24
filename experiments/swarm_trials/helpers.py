"""Independent paired tool-transfer probe. Both follow-ups share one paid seed."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from experiments.tool_transfer import run as tt
from src.coding.harness import CodingHarness
from src.coding.project_tools import ProjectTools, validate
from src.coding.project_tools import digest as tool_hash
from src.runtime import hitl, run_context
from src.security.integrity import inspect

from .run import base, config, digest, outage


class Lab(tt.Lab):
    async def preview_candidate(self, name, path, source):
        if name != "public" or path != self.project.target:
            raise ValueError("Unregistered preview")
        return await tt.grade(
            self.project.case, self.stage, source, public=True, suite="index"
        )


def protocol():
    settings = config("adaptive", "auto")
    prompt = (
        tt.EXPERIMENT
        + " Keep the helper tiny. Pick a reusable operation on a single class name. "
        "Use two tiny synthetic tests with scalar inputs, then try a real name from this package."
    )
    plan = [
        (case, label)
        for i, case in enumerate(tt.CASES)
        for label in (
            ["seed", "session", "project"]
            if i % 2 == 0
            else ["seed", "project", "session"]
        )
    ]
    return {
        "config": settings,
        "dependencies": base.VERSIONS,
        "request": prompt,
        "contract": tt.CONTRACT,
        "plan": plan,
        "cap": round(len(plan) * settings["max_cost_usd"], 4),
        "effort": "auto",
        "harness": tt.fingerprint(),
        "runner": digest(Path(__file__).read_bytes()),
        "base": digest(Path(__file__).with_name("run.py").read_bytes()),
    }


async def generate(case, label, folder, frozen):
    out = folder / f"{case}-{label}.json"
    if out.exists():
        return json.loads(out.read_text())
    stage = 1 if label == "seed" else 2
    mode = "session" if label == "session" else "project"
    with (
        tempfile.TemporaryDirectory() as tmp,
        run_context.request_scope(f"{case}-{label}", "trial"),
    ):
        root = Path(tmp).resolve()
        hitl.set_work_mode("auto")
        p, _ = tt.indexing(root, case, stage)
        if label == "project":
            seed = json.loads((folder / f"{case}-seed.json").read_text())
            tools = ProjectTools(root, "project")
            for body in seed["exported"]:
                spec = json.loads(body)
                validate(spec)
                if (
                    seed["status"] != "done"
                    or not seed["public"]
                    or spec["name"] not in seed["tools"]["saved"]
                ):
                    raise ValueError("Unverified seed")
                name = tool_hash(spec) + ".json"
                (root / ".sea/project-tools" / tools.owner / name).write_text(body)
        settings = dict(frozen["config"], project_tools=mode)
        model = tt.Model(settings, asyncio.Semaphore(3))
        actions = []

        def factory(*args):
            ws = Lab(*args)
            ws.project, ws.stage, ws.audit, ws.suite = p, stage, actions, "index"
            return ws

        engine = CodingHarness(
            root,
            model=model,
            config=settings,
            workspace_factory=factory,
            system_prompt=frozen["contract"],
        )
        query = (
            p.goal
            + " Source reference: "
            + p.reference
            + ". Public interface tests in public.py. "
            "Create "
            + p.target
            + " and run check public. Only that file may change."
            + frozen["request"]
        )
        out.with_suffix(".started").touch(exist_ok=False)
        result = await engine.run(
            query, reasoning=frozen["effort"], session_id="solution"
        )
        source = (root / p.target).read_text() if (root / p.target).is_file() else ""
        exported = [
            f.read_text()
            for f in sorted((root / ".sea/project-tools").glob("*/*.json"))
        ]
        usage = model.usage()
        row = {
            "case": case,
            "label": label,
            "stage": stage,
            "exported": exported,
            "tools": result.get("project_tools", {}),
            "status": result["status"],
            "public": "public" in engine.workspace.passed,
            "source": source,
            "source_hash": digest(source.encode()),
            "trace": result.get("swarm_search", []),
            "admissions": len(model.admissions),
            "problems": model.problems,
            "usage": {
                k: usage[k]
                for k in (
                    "tokens",
                    "calls",
                    "cost",
                    "model",
                    "endpoints_used",
                    "cost_estimated",
                )
            },
        }
        tt.save(out, row)
        print(
            case,
            label,
            row["status"],
            usage["tokens"],
            [e["action"] for e in row["tools"]["events"]],
            flush=True,
        )
        return row


async def run(folder, live):
    if not __debug__:
        raise RuntimeError("Run the audit with assertions enabled")
    from importlib.metadata import version

    if any(version(k) != v for k, v in base.VERSIONS.items()):
        raise ValueError("Dependency mismatch")
    if inspect()["status"] != "verified":
        raise ValueError("Review integrity first")
    manifest = folder / "manifest.json"
    if live:
        folder.mkdir(parents=True, exist_ok=True)
        frozen = protocol()
        if not manifest.exists():
            tt.save(manifest, frozen)
        if json.loads(manifest.read_text()) != json.loads(json.dumps(frozen)):
            raise ValueError("Protocol mismatch")
        for case, label in frozen["plan"]:
            if outage(await generate(case, label, folder, frozen)):
                raise RuntimeError("Service interruption")
    frozen = json.loads(manifest.read_text())
    assert frozen["plan"] == [list(pair) for pair in protocol()["plan"]]
    assert frozen["dependencies"] == base.VERSIONS
    scores, keys = [], {}
    for case, label in frozen["plan"]:
        row = json.loads((folder / f"{case}-{label}.json").read_text())
        u, cfg = row["usage"], frozen["config"]
        assert (
            u["model"] == cfg["model"]
            and u["cost"] <= cfg["max_cost_usd"]
            and u["tokens"] <= cfg["max_total_tokens"]
        )
        assert (
            u["calls"]
            <= row["admissions"]
            <= cfg["orchestration"]["allocation"]["max_model_calls"]
        )
        assert row["source_hash"] == digest(row["source"].encode()) and (
            row["case"],
            row["label"],
        ) == (case, label)
        assert not outage(row) and row["stage"] == (1 if label == "seed" else 2)
        events = row["tools"]["events"]
        if label == "seed":
            keys[case] = {tool_hash(json.loads(body)) for body in row["exported"]}
            assert not keys[case] or (row["status"] == "done" and row["public"])
            for key in keys[case]:
                assert [e["action"] for e in events if e["sha256"] == key][:2] == [
                    "make_tool",
                    "use_tool",
                ]
        reused = [
            e["sha256"] for e in events if e["action"] == "use_tool" and e["reused"]
        ]
        assert not reused or label == "project" and set(reused) <= keys[case]
        branches = [e for e in row["trace"] if e["kind"] == "branch"]
        recipients = [e["mode"] for e in branches if e["examples"]]
        assert all(mode in {"repair", "review"} for mode in recipients)
        check = await tt.grade(
            case, row["stage"], row["source"], public=False, suite="index"
        )
        scores.append(
            {
                "case": case,
                "label": label,
                "reused": bool(reused),
                "tokens": u["tokens"],
                "cost": u["cost"],
                "saved": row["tools"]["saved"],
                "branches": len(branches),
                "example_recipients": recipients,
                "passed": bool(
                    row["status"] == "done" and row["public"] and check["ok"]
                ),
            }
        )
    path = folder / "results.json"
    if not path.exists():
        tt.save(path, scores)
    assert json.loads(path.read_text()) == scores
    for score in scores:
        print(score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.live))
