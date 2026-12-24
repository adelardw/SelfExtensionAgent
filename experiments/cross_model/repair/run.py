"""Post-hoc paired repair experiment. Frozen observed failures, no label filtering."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.coding.swarm_search import (
    LINE_INSTRUCTION,
    RULES,
    STRATEGIES,
    Draft,
    LineDraft,
    collapsed_python,
)

from .. import run as v1
from ..check import check
from ..replication import run as v2

ROOT = Path(__file__).parent
engine = v1.engine


def cases():
    for path, ds, arm in [
        (v1.ROOT, v1.tasks(), "direct"),
        (v2.ROOT, v2.tasks(), "original"),
    ]:
        for model in v1.configs():
            folder = path / model
            for key, arms in json.loads(
                (folder / "selection.json").read_text()
            ).items():
                row = json.loads(
                    (folder / (arms[arm]["used"][0] + ".json")).read_text()
                )
                if collapsed_python(row["source"]):
                    yield key, model, ds[key], row["source"]


def manifest(items):
    engine.freeze(
        ROOT / "manifest.json",
        {
            "sources": {
                str(p.name): v1.fingerprint(p.read_text())
                for p in (
                    Path(__file__),
                    Path("src/coding/swarm_search.py"),
                    ROOT / "protocol.md",
                )
            },
            "items": v1.fingerprint(items),
            "configs": v1.configs(),
        },
    )


def trial(item, live):
    key, model, task, source = item
    if check(task, source).ok:
        raise ValueError("unexpected valid source")
    instruction = (
        RULES
        + STRATEGIES["repair"]
        + " Return the complete file content only. Preserve required indentation. No fences, comments, docstrings or examples. Aim for under 45 lines."
    )
    if engine.Draft is LineDraft:
        instruction += " " + LINE_INSTRUCTION
    msg = [
        {"role": "system", "content": instruction},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": task["prompt"],
                    "target": "answer.py",
                    "draft": source,
                    "failure": "SyntaxError",
                },
                sort_keys=True,
            ),
        },
    ]
    ref = v1.fingerprint([engine.CONFIG, msg, "low"])
    row = asyncio.run(engine.request(msg, "low", ref, live))
    if row["usage"]["model"] != v1.configs()[model]["model"]:
        raise ValueError("wrong receipt")
    return key, ref


def run(live):
    if engine.inspect()["status"] != "verified":
        raise RuntimeError("unverified harness")
    items = list(cases())
    manifest(items)
    previous = engine.Draft, engine.CONFIG, engine.CALLS
    try:
        frozen = {}
        for model, config in v1.configs().items():
            subset = [t for t in items if t[1] == model]
            if not subset:
                continue
            engine.CONFIG = config
            engine.CALLS = ROOT / model
            engine.CALLS.mkdir(exist_ok=True)
            frozen[model] = {}
            for schema in [Draft, LineDraft]:
                engine.Draft = schema
                with ThreadPoolExecutor(max_workers=4) as pool:
                    frozen[model][schema.__name__] = dict(
                        pool.map(lambda item: trial(item, live), subset)
                    )
        engine.freeze(ROOT / "selection.json", frozen)
    finally:
        engine.Draft, engine.CONFIG, engine.CALLS = previous


def grade():
    from ..score import hidden

    rows = []
    items = list(cases())
    manifest(items)
    selection = json.loads((ROOT / "selection.json").read_text())
    for key, model, task, _ in items:
        for arm, refs in selection[model].items():
            row = json.loads((ROOT / model / (refs[key] + ".json")).read_text())
            ok = check(task, row["source"], hidden(key)).ok
            rows.append(
                {
                    "model": model,
                    "key": key,
                    "arm": arm,
                    "passed": ok,
                    "error": row["error"],
                    "usage": row["usage"],
                }
            )
    engine.freeze(ROOT / "scores.json", rows)
    for arm in ["Draft", "LineDraft"]:
        subset = [r for r in rows if r["arm"] == arm]
        print(
            arm,
            len(subset),
            sum(r["passed"] for r in subset),
            sum(r["usage"]["tokens"] for r in subset),
            sum(r["usage"]["cost"] for r in subset),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        grade()
    else:
        run(args.live)
