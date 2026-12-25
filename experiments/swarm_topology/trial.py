"""One-file retrieval on public snapshots. Only --live contacts a decision endpoint."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
PLAN = HERE / "shortlist.json"
RECORDS = HERE / "decisions.jsonl"
ENGINES = ("jev", "liquid")
PER_PROJECT = 24


def prepare():
    from types import SimpleNamespace

    from experiments.potential_workers.localize import corpus
    from src.coding.control import SessionControl
    from src.coding.decision import Branch
    from src.coding.minds import Mind
    from src.coding.potential import choices, key, scope
    from src.coding.selector import shortlist

    records = []
    for project in ("pandas", "sympy"):
        docs, queries, *_ = corpus(project)
        node = Mind("main", "", "inspect", "", 0, frozenset())
        owner = SimpleNamespace(
            ws=SimpleNamespace(allow_web=False, revision=0, directory=Path("fixed")),
            scheduler=SimpleNamespace(
                nodes={"main": node}, harnesses=SimpleNamespace(digest="fixed")
            ),
            workspaces={},
            readviews={},
            control=SessionControl(),
        )
        paths = {}
        for path, doc in docs.items():
            b = Branch(mode="inspect", task=doc, tools=[])
            paths[key(b)] = path
            node.potential[key(b)] = b.model_dump()
        count = 0
        for identifier, question, target, _ in sorted(queries):
            node.task = question
            node.potential_epoch = scope(owner, node)
            rows = shortlist(node, choices(owner, node))
            if len(rows) < 2:
                continue
            records.append(
                {
                    "id": identifier,
                    "project": project,
                    "goal": question,
                    "options": [
                        [paths[k], branch.task, cost] for k, branch, cost, _ in rows
                    ],
                    "reference": target,
                }
            )
            count += 1
            if count == PER_PROJECT:
                break
        print(project, count)
    with PLAN.open("x") as f:
        json.dump(records, f, indent=2, sort_keys=True)
        f.write("\n")


async def collect():
    from src.coding.decision import Branch
    from src.coding.decisions_api import DecisionsClient
    from src.coding.selector import MODELS, decide
    from src.security.integrity import require_integrity

    require_integrity()
    engines = {
        k: DecisionsClient(
            {
                "model": MODELS[k],
                "max_calls": 48,
                "max_cost_usd": 0.015,
                "max_input_bytes": 5500,
                "timeout_seconds": 10,
            }
        )
        for k in ENGINES
    }
    records = json.loads(PLAN.read_bytes())
    if not 0 < len(records) <= 48:
        raise ValueError("Invalid trial size")
    with RECORDS.open("x") as f:
        for i, row in enumerate(records):
            # Neither the target nor the paths are exposed as extra metadata.
            options = [
                (str(j), Branch(mode="inspect", task=text, tools=[]), cost, 0)
                for j, (_, text, cost) in enumerate(row["options"])
            ]
            for name in ENGINES[:: (-1 if i % 2 else 1)]:
                client = engines[name]
                before = client.usage()
                outcome = None
                error = None
                try:
                    outcome = await decide(client, row["goal"], options)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    error = type(exc).__name__
                except Exception as exc:
                    import httpx

                    if not isinstance(exc, httpx.HTTPError):
                        raise
                    error = type(exc).__name__
                after = client.usage()
                receipt = {
                    "id": row["id"],
                    "model": name,
                    "picked": outcome,
                    "error": error,
                    "attempts": after["calls"] - before["calls"],
                    "tokens": after["tokens"] - before["tokens"],
                    "nanodollars": round((after["cost"] - before["cost"]) * 1e9),
                }
                print(json.dumps(receipt, sort_keys=True), file=f, flush=True)
                if i == 0:
                    print(name, error, after["tokens"], flush=True)
                await asyncio.sleep(0.2)
            if i == 0 and not any(engine.tokens for engine in engines.values()):
                raise RuntimeError("No metered decision response")


def evaluate():
    panel = json.loads(PLAN.read_bytes())
    receipts = [json.loads(line) for line in RECORDS.read_text().splitlines()]
    index = {(r["id"], r["model"]): r for r in receipts}
    expected = {(q["id"], m) for q in panel for m in ENGINES}
    if (
        set(index) != expected
        or len(index) != len(receipts)
        or len(index) != 2 * len(panel)
    ):
        raise ValueError("Incomplete or duplicate comparisons")
    scores = {}
    for project in ("pandas", "sympy", "all"):
        count = Counter()
        for row in panel:
            if project not in (row["project"], "all"):
                continue
            paths = [o[0] for o in row["options"]]
            correct = row["reference"]
            base = paths[0] == correct
            count.update(n=1, local=int(base), reachable=int(correct in paths))
            for m in ENGINES:
                r = index[row["id"], m]
                if r["picked"] not in [None, *(str(i) for i in range(len(paths)))]:
                    raise ValueError("Unknown alternative")
                picked = int(r["picked"] or 0)
                hit = paths[picked] == correct
                for field, value in {
                    "hits": hit,
                    "changes": picked != 0,
                    "wins": hit and not base,
                    "losses": base and not hit,
                    "errors": r["error"] is not None,
                    "abstain": r["picked"] is None,
                    "tokens": r["tokens"],
                    "calls": r["attempts"],
                    "nanodollars": r["nanodollars"],
                }.items():
                    count[m + "_" + field] += int(value)
        scores[project] = dict(count)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.live:
        asyncio.run(collect())
    else:
        print(json.dumps(evaluate(), indent=2, sort_keys=True))
