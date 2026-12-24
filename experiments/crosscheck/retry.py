"""Exploratory paired repair. Admit every publicly passing file, blind to hidden scores."""

import argparse
import asyncio
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps, grade
from src.coding.supervisor import _active

from . import run
from .audit import audit, core, demand, read

ROOT = run.ROOT / "retry"
pilot = run.pilot
digest = run.crosscheck.fingerprint


def blocks():
    # The earlier pilot made zero changes. Include both arms and cases
    # where that pilot lacked capacity to branch. No hidden results here.
    for i in range(len(run.CASES)):
        for name, model, arm in run.jobs(i):
            path = run.ROOT / "runs" / f"{name}-{run.MODELS.index(model)}-{arm}.json"
            draft = read(path)
            demand(
                (name, model, arm)
                == (draft["case"], draft["usage"]["model"], draft["arm"]),
                "source",
            )
            if draft["public"]:
                demand(draft["answer"].strip(), "empty public answer")
                yield name, model, arm, draft["answer"]


def protocol(items):
    demand(core.inspect()["status"] == "verified", "integrity")
    original = read(run.ROOT / "manifest.json")
    inventory = core.source_hashes()
    historical = inventory.copy()
    historical["src/harness/crosscheck.py"] = digest(
        (run.ROOT / "original/pilot.snapshot").read_text()
    )
    demand(core.fingerprint(historical) == original["sources"], "historical sources")
    return {
        "base": core.fingerprint(original),
        "sources": core.fingerprint(inventory),
        "scripts": {
            n: digest((run.ROOT / n).read_text())
            for n in ("run.py", "tasks.py", "retry.py")
        },
        "blocks": [[n, m, arm, digest(src)] for n, m, arm, src in items],
        "settings": {m: run.settings("recursive", m) for m in run.MODELS},
        "design": "Every public answer in both arms. Fixed initial write, check and finish. Only isolated workers call OpenRouter. Compare hidden outcomes on identical starting files. Exploratory, not fresh or independent of pilot.",
    }


def fixed_model(case, draft):
    class Fixed(pilot.Model):
        steps = 0

        async def __call__(self, messages, schema, effort):
            if _active.get() != "main":
                return await super().__call__(messages, schema, effort)
            self.steps += 1
            if self.steps == 1:
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": case.target, "content": draft},
                    }
                )
            if self.steps == 2:
                return schema.model_validate(
                    {"action": "tool", "tool": "check", "args": {"name": "public"}}
                )
            return schema.model_validate(
                {"action": "finish", "summary": "Fixed draft replay."}
            )

    return Fixed


async def score(items):
    audit()
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for name, model, arm, draft in items:
            case = run.CASES[name]
            path = ROOT / arm / pilot.path_for(name, model, "recursive").name
            result = read(path)
            u = result["usage"]
            demand(
                (result["case"], u["model"], result["arm"])
                == (name, model, "recursive"),
                "identity",
            )
            demand(
                path.with_suffix(".started").is_file()
                and "main" not in result["actors"],
                "unexpected generation",
            )
            events = result["events"]
            first = next((e for e in events if e["kind"] == "preview"), {})
            selected = next(
                (e.get("selected") for e in events if e["kind"] == "selection"), None
            )
            source = digest(draft)
            final = digest(result["answer"])
            replacements = [e for e in events if e["kind"] == "crosscheck-replace"]
            demand(len(replacements) <= 1, "multiple replacements")
            if replacements:
                demand(
                    replacements[0]["source"] == source
                    and replacements[0]["replacement"] == selected,
                    "untracked replacement",
                )
            before = bool((await grade(case, draft, True, runtime))["ok"])
            after = bool((await grade(case, result["answer"], True, runtime))["ok"])
            valid = pilot.analysis.within(result)
            unchanged = final == source
            faithful = bool(
                first.get("digest") == source
                and first["ok"]
                and selected == final
                and (unchanged or replacements)
            )
            ok = bool(
                faithful
                and after
                and valid
                and result["public"]
                and result["status"] == "done"
            )
            differences = next(
                (e["differences"] for e in events if e["kind"] == "crosscheck-compare"),
                None,
            )
            rows.append(
                {
                    "case": name,
                    "model": model,
                    "origin": arm,
                    "source": source,
                    "final": final,
                    "hash": core.fingerprint(result),
                    "faithful": faithful,
                    "before": before,
                    "after": after,
                    "ok": ok,
                    "within": valid,
                    "changed": not unchanged,
                    "differences": differences,
                    "reasons": [
                        e["reason"]
                        for e in events
                        if e["kind"] in {"crosscheck-reject", "crosscheck-retain"}
                    ],
                    "method": replacements[0]["method"] if replacements else None,
                    "cost": u["cost"],
                    "calls": u["calls"],
                    "tokens": u["tokens"],
                }
            )
    totals = dict(
        count=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "before",
                "after",
                "ok",
                "within",
                "faithful",
                "changed",
                "cost",
                "calls",
                "tokens",
            )
        },
        wins=sum(not r["before"] and r["ok"] for r in rows),
        losses=sum(r["before"] and not r["ok"] for r in rows),
        conflicts=sum(bool(r["differences"]) for r in rows),
        compared=sum(r["differences"] is not None for r in rows),
        reasons=dict(Counter(reason for r in rows for reason in r["reasons"])),
    )
    core.freeze(ROOT / "scores.json", {"rows": rows, "totals": totals})
    print(totals)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(8))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    items = list(blocks())
    if args.action == "prepare":
        audit()
        for arm in run.ARMS:
            (ROOT / arm).mkdir(parents=True, exist_ok=True)
    else:
        demand((ROOT / "manifest.json").is_file(), "prepare first")
    core.freeze(ROOT / "manifest.json", protocol(items))
    with (
        patch.object(pilot, "CASES", run.CASES),
        patch.object(pilot, "Lab", run.past.ProjectLab),
        patch.object(pilot, "settings", run.settings),
        patch.object(pilot.analysis, "settings", run.settings),
    ):
        if args.action == "score":
            await score(items)
        elif args.action != "prepare":
            if not args.live:
                parser.error("--live required")
            for name, model, arm, draft in items[int(args.action) :: 8]:
                with (
                    patch.object(pilot.run, "RESULTS", ROOT / arm),
                    patch.object(pilot, "Model", fixed_model(run.CASES[name], draft)),
                ):
                    await pilot.trial(name, model, "recursive")


if __name__ == "__main__":
    asyncio.run(main())
