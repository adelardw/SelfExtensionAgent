"""Offline compiler ablation. The proposal policy sees only the declaration prefix."""

import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.diverse_lean.run import DECL, MASK, MODULES, d
from src.harness.body_edit import Region
from src.harness.failure_feedback import Feedback, split_binder

EXCLUDED = set(MODULES) | {"OfFn", "ToArray", "FinRange", "Count"}


def select():
    path = d.r.sources.tree("lean") / "src/Init/Data/List"
    for p in sorted(path.glob("*.lean")):
        if p.stem in EXCLUDED:
            continue
        text = p.read_text()
        count = 0
        for match in DECL.finditer(text):
            left = text[: match.start()]
            header = match[0]
            if left.count("namespace List\n") != 1 or "end List\n" in left:
                continue
            extra = split_binder(header)
            chunk = re.match(r"(?:  [^\n]*\n)+", text[match.end() :])
            if not extra or not chunk:
                continue
            right = text[match.end() + len(chunk[0]) :]
            if right.lstrip("\n").startswith((" ", "|")):
                continue
            yield p.stem, match[1], left, header, chunk[0], right, extra
            count += 1
            if count == 2:
                break


async def run():
    output = []
    for module, name, left, header, original, right, extra in select():
        region = Region("Masked.lean", header, MASK.rstrip(), "  ")
        old = header + MASK.rstrip()
        state = SimpleNamespace(
            before=left + old, old=old, joint=SimpleNamespace(compact=True)
        )
        proposals = [
            (k, body.removeprefix(header) + "\n")
            for body, k, _ in Feedback(state, region).tactics()
        ]
        before = [p for p in proposals if p[0] != "split-binder"][:3]
        after = proposals[:3]
        assert (
            after == before[:1] + [("split-binder", "  " + extra + "\n")] + before[1:2]
        )
        row = {"module": module, "name": name}
        case = SimpleNamespace(
            domain="lean",
            suite="List." + name,
            parts=lambda left=left, header=header, original=original, right=right: (
                left + header,
                original,
                MASK,
                right,
            ),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache = {}

            async def grade(body, cache=cache, case=case, root=root):
                if body not in cache:
                    result = await d.r.base.LEAN_GRADE(case, body, root, True)
                    cache[body] = result["ok"]
                return cache[body]

            row["original"] = await grade(original)
            row["masked"] = await grade(MASK)
            if row["original"] and not row["masked"]:
                for arm, choices in (("current", before), ("cases", after)):
                    row[arm] = []
                    for kind, body in choices:
                        passed = await grade(body)
                        row[arm].append([kind, passed])
                        if passed:
                            break
            print(json.dumps(row), flush=True)
            output.append(row)
    recorded = json.loads(Path(__file__).with_name("report.json").read_text())
    if recorded != output:
        raise ValueError("Compiler replay differs from saved ablation")
    print(f"Matched {len(output)} compiler comparisons")


if __name__ == "__main__":
    asyncio.run(run())
