"""Rescore each intervention against the original unmodified hidden suite."""

import asyncio
import json

from . import score, witness
from .report import evaluate, load_job, read, summarize
from .run import HERE, F, core


def load():
    protocol = read(witness.ROOT / "plan.json")
    if any(protocol[k] != v for k, v in witness.design().items()):
        raise ValueError("protocol mismatch")
    sources = witness.inputs()
    if len(protocol["tests"]) != len(sources):
        raise ValueError("missing probe")
    rows = []
    states = {}
    expected = []
    pilot = (
        read(HERE / "score.json")["checks"] | read(HERE / "report.json")["with_sklearn"]
    )
    for i, (r, test) in enumerate(zip(sources, protocol["tests"], strict=True)):
        if [test[k] for k in ("arm", "key", "model", "case")] != [
            r[k] for k in ("arm", "final", "model_index", "case")
        ]:
            raise ValueError("mismatched probe")
        expected.append([test["ok"], pilot[r["case"]][r["final"]]["ok"]])
        if r["model_index"] or test["ok"]:
            continue
        for arm in ("single", "swarm"):
            root = witness.ROOT / str(i)
            c = r["case"]
            data = load_job(root, [c, 0, arm], {c: r["initial"]})
            state = read(root / f"{c}-0-{arm}.state.json")
            preview = next(p for p in data["previews"] if p["actor"] == "main")
            if (
                state != states.setdefault(i, state)
                or state["draft"] != r["final"]
                or state["budget"]["accounted"]
                or preview
                != {
                    "actor": "main",
                    "after_request": 0,
                    "candidate": r["final"],
                    "ok": False,
                }
            ):
                raise ValueError("bad fork")
            rows.append((i, data))
    if sorted(protocol["jobs"]) != sorted([i, r["arm"]] for i, r in rows):
        raise ValueError("job mismatch")
    return rows, expected


async def main():
    rows, probes = load()
    checks = await evaluate([r for _, r in rows], True)
    result = {"checks": checks, "input": F(rows), "probe_vs_hidden": probes, "rows": []}
    for i in sorted({i for i, _ in rows}):
        matched = [r for j, r in rows if j == i]
        for item, raw in zip(
            summarize(matched, checks, True)["rows"], matched, strict=True
        ):
            item["source_index"] = i
            item["task"] = item["case"]
            item["case"] += f"-{i}"
            item["final_actor"] = next(
                (p["actor"] for p in raw["previews"] if p["candidate"] == raw["final"]),
                None,
            )
            result["rows"].append(item)
    result["all"] = score.aggregate(result["rows"])
    print(json.dumps(result["all"], indent=1))
    path = witness.ROOT / "score.json"
    if path.exists():
        previous = read(path)
        for obj in [previous, result]:
            obj["checks"] = {
                c: {k: r["ok"] for k, r in rows.items()}
                for c, rows in obj["checks"].items()
            }
        if previous != result:
            raise ValueError("changed outcomes")
    else:
        core.freeze(path, result)


if __name__ == "__main__":
    asyncio.run(main())
