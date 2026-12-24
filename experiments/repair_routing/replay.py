"""Exploratory paired repair from every nonempty, publicly failing solo artifact."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import copy_deps, grade
from src.coding.supervisor import _active

from . import run

ROOT = run.ROOT / "replay"
ARMS = ("legacy", "cold", "recursive")
pilot = run.pilot


def blocks():
    # Never condition admission on the hidden score, model outcome of a swarm or diagnosis.
    result = []
    for case in run.CASES:
        for i, model in enumerate(run.MODELS):
            path = run.ROOT / "runs" / f"{case}-{i}-solo.json"
            row = json.loads(path.read_bytes())
            assert (case, model, "solo") == (
                row["case"],
                row["usage"]["model"],
                row["arm"],
            )
            if row["answer"].strip() and not row["public"]:
                result.append((case, model, row["answer"]))
    return result


def digest(s):
    return sha256(s.encode()).hexdigest()


def protocol(items):
    spec = json.loads((run.ROOT / "manifest.json").read_bytes())
    assert spec["sources"] == pilot.core.fingerprint(pilot.core.source_hashes())
    assert pilot.core.inspect()["status"] == "verified"
    return {
        "base": pilot.core.fingerprint(spec),
        "script": digest(Path(__file__).read_text()),
        "runner": digest(Path(run.__file__).read_text()),
        "blocks": [[name, model, digest(draft)] for name, model, draft in items],
        "arms": list(ARMS),
        "order": [ARMS[i % 3 :] + ARMS[: i % 3] for i in range(len(items))],
        "design": "Same failed solo draft injected instead of first generation. Subsequent calls live. No hidden score for inclusion. Exploratory, do not pool.",
    }


def replay_model(case, draft):
    class Replay(pilot.Model):
        used = False

        async def __call__(self, messages, schema, effort):
            if not self.used:
                assert _active.get() == "main"
                self.used = True
                return schema.model_validate(
                    {
                        "action": "tool",
                        "tool": "write",
                        "args": {"path": case.target, "content": draft},
                    }
                )
            return await super().__call__(messages, schema, effort)

    return Replay


async def score(items):
    rows = []
    with TemporaryDirectory() as d:
        runtime = Path(d).resolve()
        copy_deps(runtime)
        for name, model, draft in items:
            case = run.CASES[name]
            for arm in ARMS:
                path = pilot.path_for(name, model, arm)
                data = json.loads(path.read_bytes())
                u = data["usage"]
                assert (data["case"], u["model"], data["arm"]) == (name, model, arm)
                previews = [
                    x
                    for x in data["events"]
                    if x["kind"] == "preview" and x["actor"] == "main"
                ]
                assert not previews or (
                    previews[0]["digest"] == digest(draft) and not previews[0]["ok"]
                )
                passed = (await grade(case, data["answer"], True, runtime))["ok"]
                valid = pilot.analysis.within(data)
                ok = bool(
                    previews
                    and passed
                    and valid
                    and data["public"]
                    and data["status"] == "done"
                )
                rows.append(
                    dict(
                        case=name,
                        model=model,
                        arm=arm,
                        hash=pilot.core.fingerprint(data),
                        first=bool(previews),
                        ok=ok,
                        public=data["public"],
                        within=valid,
                        cost=u["cost"],
                        tokens=u["tokens"],
                        calls=u["calls"],
                        domain=case.domain,
                    )
                )
    totals = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        totals[arm] = {
            k: round(sum(r[k] for r in group), 8)
            for k in ("ok", "first", "public", "within", "calls", "cost", "tokens")
        }
        totals[arm]["domain"] = dict(Counter(r["domain"] for r in group if r["ok"]))
    paired = {}
    for other in ARMS[:-1]:
        pairs = {(r["case"], r["model"], r["arm"]): int(r["ok"]) for r in rows}
        deltas = {
            (name, model): pairs[name, model, "recursive"] - pairs[name, model, other]
            for name, model, _ in items
        }
        effects = [
            sum(d for (c, m), d in deltas.items() if c == name) for name in run.CASES
        ]
        paired[other] = dict(
            wins=sum(x > 0 for x in deltas.values()),
            losses=sum(x < 0 for x in deltas.values()),
            p=pilot.analysis.sign_test(effects),
        )
    pilot.core.freeze(
        ROOT / "scores.json", dict(totals=totals, paired=paired, rows=rows)
    )
    print(totals, paired)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(10))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    items = blocks()
    spec = protocol(items)
    if args.action == "prepare":
        (ROOT / "runs").mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as d:
            runtime = Path(d).resolve()
            copy_deps(runtime)
            for name, _, draft in items:
                assert not (await grade(run.CASES[name], draft, False, runtime))[
                    "ok"
                ], name
        print("blocks", len(items))
    elif not (ROOT / "manifest.json").exists():
        parser.error("prepare first")
    pilot.core.freeze(ROOT / "manifest.json", spec)
    with (
        patch.object(pilot, "CASES", run.CASES),
        patch.object(pilot, "Lab", run.ProjectLab),
        patch.object(pilot.run, "RESULTS", ROOT / "runs"),
        patch.object(pilot, "settings", run.settings),
        patch.object(pilot.analysis, "settings", run.settings),
    ):
        if args.action == "score":
            await score(items)
        elif args.action != "prepare":
            if not args.live:
                parser.error("--live required")
            for i in range(int(args.action), len(items), 10):
                name, model, draft = items[i]
                with patch.object(pilot, "Model", replay_model(run.CASES[name], draft)):
                    for arm in spec["order"][i]:
                        await pilot.trial(name, model, arm)


if __name__ == "__main__":
    asyncio.run(main())
