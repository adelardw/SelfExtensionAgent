"""One revised policy, fixed first draft and no additional inference for baselines."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from src.coding.swarm_search import LINE_INSTRUCTION, LineDraft, collapsed_python
from src.harness.contracts import materialize_once

from .. import run as base
from ..audit import archived
from ..run import CASES, MODELS, PROOFS, ROOT, engine, fingerprint, read, source_hashes

HERE = Path(__file__).parent
RAW = engine.request


def plan():
    tasks = archived()
    engine.freeze(
        HERE / "manifest.json",
        {
            "core": fingerprint(source_hashes()),
            "files": {
                p.name: fingerprint(p.read_text())
                for p in (Path(__file__), HERE / "protocol.md", ROOT / "manifest.json")
            },
            "initial": {
                m: {
                    c: fingerprint(read(ROOT / m / (c + ".selection.json")))
                    for c in CASES
                }
                for m in MODELS
            },
        },
    )
    return tasks


async def run(model, live):
    tasks = plan()
    dest = HERE / model
    dest.mkdir(exist_ok=True)
    for case in CASES:
        previous = read(ROOT / model / (case + ".selection.json"))
        first = previous["arms"]["contracts"]["used"][0]
        if case in PROOFS or len(previous["arms"]["contracts"]["used"]) == 1:
            engine.freeze(
                dest / (case + ".selection.json"),
                {**previous, "arms": {"contracts": previous["arms"]["contracts"]}},
            )
            continue
        row = read(ROOT / model / (first + ".json"))
        alternative = materialize_once(row["source"], tasks[case]["goal"])
        if alternative:
            ok = (await base.grade(case, alternative))["ok"]
            if ok:
                key = fingerprint(alternative)
                aa = {
                    "pick": key,
                    "checks": [fingerprint(row["source"]), key],
                    "events": [{"kind": "iterator", "ok": True}],
                    "used": [first],
                    "tokens": row["usage"]["tokens"],
                    "cost": round(row["usage"]["cost"], 10),
                }
                engine.freeze(
                    dest / (case + ".selection.json"),
                    {
                        "arms": {"contracts": aa},
                        "public": {key: True, fingerprint(row["source"]): False},
                        "artifacts": {
                            key: alternative,
                            fingerprint(row["source"]): row["source"],
                        },
                    },
                )
                print(case, "iterator", flush=True)
                continue

        async def sample(messages, effort, key, live, first=first, row=row):
            if key == first:
                return row
            packet = json.loads(messages[1]["content"])
            hints = packet.get("possible_issues", {})
            as_lines = hints.get("line_recovery") or collapsed_python(
                packet.get("draft")
            )
            changed = [dict(m) for m in messages]
            if as_lines:
                changed[0]["content"] = changed[0]["content"].replace(
                    "Return JSON with one string field content containing source with real line breaks.",
                    LINE_INSTRUCTION,
                )
            if packet.get("target_function"):
                changed[0]["content"] += (
                    " Read only the target's contract. Use peer functions by name. Do not implement peers. Respect train-only statistics, iterator consumption, shapes and original labels where relevant."
                )
            if (
                not (dest / (key + ".json")).exists()
                and len(list(dest.glob("*.started"))) >= 20
            ):
                raise RuntimeError("cap")
            with patch.object(engine, "Draft", LineDraft if as_lines else base.Draft):
                return await RAW(changed, effort, key, live)

        with (
            patch.multiple(
                base, ROOT=HERE, ARMS=("contracts",), CHECKS=9 if alternative else 10
            ),
            patch.multiple(
                engine,
                CONFIG=MODELS[model],
                CALLS=dest,
                Draft=base.Draft,
                request=sample,
            ),
        ):
            await base.trial(case, tasks[case], model, live)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    asyncio.run(run(args.model, args.live))
