"""Compiler-only comparison with a masked proof. No LLM, no training or updates."""

import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.diverse_followup.run import CASES, d
from src.harness.body_edit import Region
from src.harness.failure_feedback import Feedback

MODULES = ("Range", "Pairwise", "Zip", "TakeDrop", "Attach", "MapIdx")
DECL = re.compile(
    r"(?m)^(?:@\[[^\n]*?\] *)?theorem ([A-Za-z][A-Za-z0-9_']*) [^\n]*:= by\n"
)
MASK = "  fail\n"


def methods(left, header):
    # The proposal path sees neither original tactics nor following declarations.
    old = header + MASK.rstrip()
    state = SimpleNamespace(before=left + old, old=old)
    reg = Region("Masked.lean", header, MASK.rstrip(), "  ")
    return [
        (kind, new.removeprefix(header) + "\n")
        for new, kind, _ in Feedback(state, reg).tactics()
    ]


def panel(text):
    rows = []
    for match in DECL.finditer(text):
        left = text[: match.start()]
        header = match[0]
        if left.count("namespace List\n") != 1 or "end List\n" in left:
            continue
        chunk = re.match(r"(?:  [^\n]*\n)+", text[match.end() :])
        if not chunk:
            continue
        end = match.end() + len(chunk[0])
        if text[end:].lstrip("\n").startswith((" ", "|")):
            continue
        proposals = methods(left, header)
        if len(rows) < 2 or proposals[0][0] == "rewrite":
            rows.append((match[1], left + header, chunk[0], text[end:], proposals))
        if len(rows) == 3:
            break
    return rows


async def evaluate(root, name, left, original, right, proposals):
    case = SimpleNamespace(
        domain="lean", suite="List." + name, parts=lambda: (left, original, MASK, right)
    )
    cache = {}

    async def verify(body):
        if body not in cache:
            cache[body] = (await d.r.base.LEAN_GRADE(case, body, root, True))["ok"]
        return cache[body]

    row = {
        "theorem": name,
        "original": await verify(original),
        "masked": await verify(MASK),
    }
    if not row["original"] or row["masked"]:
        return row
    for key, options in (
        ("fixed", [p for p in proposals if p[0] != "rewrite"]),
        ("adaptive", proposals),
    ):
        row[key] = []
        for kind, body in options[:3]:
            ok = await verify(body)
            row[key].append([kind, ok])
            if ok:
                break
    return row


async def run():
    data = {}
    for module in MODULES:
        text = (
            d.r.sources.tree("lean") / f"src/Init/Data/List/{module}.lean"
        ).read_text()
        with TemporaryDirectory() as tmp:
            data[module] = [
                await evaluate(Path(tmp).resolve(), *task) for task in panel(text)
            ]
    c = CASES["reverse"]
    a, b, _, e = c.parts()
    with TemporaryDirectory() as tmp:
        known = await evaluate(
            Path(tmp).resolve(),
            "countP_reverse",
            a,
            b,
            e,
            methods(a[: -len(c.before)], c.before),
        )
    result = {"modules": data, "development_only": known}
    d.r.field.core.freeze(Path(__file__).with_name("report.json"), result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(run())
