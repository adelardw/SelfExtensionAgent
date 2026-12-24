"""Paired repair. Share a model-generated prefix through the first live check only."""

import asyncio
import contextvars
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.discovery import early, run
from experiments.discovery.transport import Diagnostic
from src.coding.budget import budget_for
from src.coding.swarm_search import SwarmSearch
from src.harness.recovery import fingerprint

ROOT = Path(__file__).parent
HERE = ROOT / "trial"
ORIGINAL = run.config
OLD = run.TASKS
CURRENT = contextvars.ContextVar("pair")
# Re-use prior public benchmarks with their original goals, evaluators and withheld tests.
TASKS = {**OLD, "click": early.TASKS["click"], "httpx": early.TASKS["httpx"]}
REF = run.reference
GEN = run.generate


def reference(case):
    return REF(case) if case == "starlette" else early.reference(case)


def generate(case):
    return GEN(case) if case == "starlette" else early.generate(case)


def config(model, arm):
    return {**ORIGINAL(model, "search"), "swarm_rebuild": arm == "rebuild"}


def jobs():
    for i, case in enumerate(TASKS):
        for m in range(2):
            for r in range(2):
                yield (
                    case,
                    r,
                    m,
                    ("prior", "rebuild")
                    if (i + m + r) % 2 == 0
                    else ("rebuild", "prior"),
                )


def manifest():
    row = run.manifest()
    row.update(
        driver=fingerprint(Path(__file__).read_text()),
        early=fingerprint(Path(early.__file__).read_text()),
        diagnostic=fingerprint(
            Path(sys.modules[Diagnostic.__module__].__file__).read_text()
        ),
        jobs=list(jobs()),
        configs=[
            config(model, arm) for model in run.MODELS for arm in ("prior", "rebuild")
        ],
        protocol="Three prior tasks, two models, two repetitions. Alternate branch order. Reuse up to first live check only if actor, effort, output cap and schema match. "
        "Charge replayed tokens, calls and USD to second branch. Check equality of artifact hashes. "
        "Report all attempts and separate matched initial failures. No claims on unseen tasks.",
    )
    return row


class Observer(Diagnostic):
    @property
    def log(self):
        return CURRENT.get()["actions"]

    async def execute(self, name, args, readonly=False):
        result = await super().execute(name, args, readonly)
        ctx = CURRENT.get()
        if name == "check" and not ctx["checked"]:
            ctx["checked"] = True
            file = self.path(self.project.target)
            ctx["initial"] = (
                self.file_digest(self.project.target) if file.is_file() else None
            )
            ctx["first_ok"] = result.get("ok")
            ctx["witness"] = "counterexample" in result.get("output", "")
        return result


RECORD = SwarmSearch.record


def observe_event(self, kind, **fields):
    if kind.startswith("rebuild-"):
        CURRENT.get()["reconstruction"].append([kind, fields])
    return RECORD(self, kind, **fields)


class Twin(run.TrialModel):
    async def _request(self, messages, schema, effort, *, output_cap=None):
        from src.coding.supervisor import _active

        ctx = CURRENT.get()
        records = ctx["records"]
        if ctx["checked"] or ctx["diverged"]:
            return await super()._request(
                messages, schema, effort, output_cap=output_cap
            )
        index = len(self.admissions)
        # Match actor and response format within the same task. State packets include clocks and workspace IDs.
        key = (_active.get(), schema.model_json_schema(), effort, output_cap)
        if ctx["second"]:
            if (
                index < len(records)
                and records[index][0] == key
                and len(self.admissions) < run.MAX_CALLS
            ):
                _, answer, inc, receipt = records[index]
                with budget_for(self).reserve(inc["tokens"]) as slot:
                    slot.sent = True
                    slot.actual = inc["tokens"]
                    self.input_tokens += inc["tokens_in"]
                    self.output_tokens += inc["tokens_out"]
                    self.cost += inc["cost"]
                    self.calls += inc["calls"]
                    self.admissions.append(_active.get())
                    self.context_receipt = receipt
                    ctx["replay"].append(inc)
                    return schema.model_validate(answer)
            ctx["diverged"] = True
            return await super()._request(
                messages, schema, effort, output_cap=output_cap
            )
        before = self.usage()
        try:
            answer = await super()._request(
                messages, schema, effort, output_cap=output_cap
            )
        except Exception:
            ctx["diverged"] = True
            raise
        after = self.usage()
        inc = {
            k: after[k] - before[k]
            for k in ("cost", "tokens", "tokens_in", "tokens_out", "calls")
        }
        records.append((key, answer.model_dump(), inc, self.context_receipt))
        return answer


async def pair(case, r, m, arms):
    records = []
    for i, arm in enumerate(arms):
        path = HERE / f"{case}-{r}-{m}-{arm}.json"
        path.with_suffix(".started").touch(exist_ok=False)
        ctx = {
            "reconstruction": [],
            "records": records,
            "actions": [],
            "second": bool(i),
            "checked": False,
            "diverged": False,
            "replay": [],
        }
        token = CURRENT.set(ctx)
        try:
            row = await run.run_one(case, r, m, arm)
        except Exception as exc:  # noqa: BLE001 -- retain failed assignment
            row = {"solved": False, "error": type(exc).__name__}
        finally:
            CURRENT.reset(token)
        ctx.pop("records")
        row.update(ctx)
        run.save(path, row)
        print(
            path.stem,
            row.get("status"),
            row.get("error"),
            row.get("witness"),
            row.get("solved"),
            len(row["replay"]),
            row.get("experiments"),
        )


async def main(action):
    HERE.mkdir(exist_ok=True)
    spec = HERE / "manifest.json"
    with (
        patch.object(SwarmSearch, "record", observe_event),
        patch.multiple(
            run,
            TASKS=TASKS,
            reference=reference,
            generate=generate,
            config=config,
            Lab=Observer,
            TrialModel=Twin,
        ),
    ):
        # The frozen driver's extraction only records event labels. Include reconstruction as well.
        if action == "freeze":
            run.save(spec, manifest())
            return
        if action != "live" or json.loads(spec.read_text()) != json.loads(
            json.dumps(manifest())
        ):
            raise ValueError("Invalid run")
        gate = asyncio.Semaphore(4)

        async def submit(j):
            async with gate:
                await pair(*j)

        await asyncio.gather(*(submit(j) for j in jobs()))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
