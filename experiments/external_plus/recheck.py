"""Regrade external Python results with a separate reference process. No inference."""

import ast
import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import Workspace

from .cases import SOURCES, example, ranked
from .report import audit, confirm, core, formats, pilot, run


async def separate(r, case):
    name = r["entry_point"]
    args, _ = example(r)
    inputs = [x for x in r["base_input"] + r["plus_input"] if x != args]
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        ws = Workspace(root, root / ".sea" / "check", {})
        try:
            path = ws.scratch / "results.txt"
            (root / "oracle.py").write_text(
                r["prompt"]
                + r["canonical_solution"]
                + f"\nwith open({str(path)!r},'x') as out:\n for args in {inputs!r}:\n  print(repr({name}(*args)),file=out)\n"
            )
            result = await ws.command(
                [sys.executable, "-I", "-B", "oracle.py"], timeout=10, clean_room=True
            )
            if not result["ok"] or path.stat().st_size > 8_000_000:
                raise RuntimeError(r["task_id"] + " reference failed")
            expected = [
                ast.literal_eval(line) for line in path.read_text().splitlines()
            ]
        finally:
            ws._scratch.cleanup()
    if len(expected) != len(inputs):
        raise ValueError("incomplete oracle")
    script = f"for args, expected in {list(zip(inputs, expected, strict=True))!r}:\n    assert {name}(*args)==expected\n"
    return replace(case, independent=script), len(inputs)


async def main():
    by_id = {
        r["task_id"].replace("/", "_"): r
        for name in SOURCES
        for _, _, r in ranked(name)
    }
    matches = {}
    n_inputs = {}
    results = {}
    for series in (pilot, confirm, formats):
        rows = audit(series)
        for key, c in series.CASES.items():
            if key not in matches:
                matches[key], n_inputs[key] = await separate(by_id[key], c)
                ref = by_id[key]
                control = await run.grade(
                    matches[key],
                    {"solution.py": ref["prompt"] + ref["canonical_solution"]},
                    True,
                )
                if not control["ok"]:
                    raise ValueError(f"{key} reference and test disagree")
        results[series.ROOT.name] = block = []
        for row in rows:
            outcome = await run.grade(matches[row["case"]], row["answer"], True)
            block.append(
                {
                    "hash": row["hash"],
                    "hidden": outcome["ok"],
                    "matches": outcome["ok"] == row["hidden"],
                    "timeout": bool(outcome.get("timed_out")),
                }
            )
        print(
            series.ROOT.name, len(block), sum(r["matches"] for r in block), flush=True
        )
    core.freeze(
        Path(__file__).with_name("recheck.json"),
        {
            "inputs": n_inputs,
            "results": results,
            "script_hash": core.fingerprint(Path(__file__).read_text()),
        },
    )


if __name__ == "__main__":
    asyncio.run(main())
