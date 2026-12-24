"""Compiler-only ablation. Existing policies and a prefix-only structural alternative."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.diverse_lean.run import DECL, MASK, d
from src.harness.body_edit import Region
from src.harness.failure_feedback import Feedback

from .run import HERE, F, core, sources


def proposals(prefix, header):
    # No proof bodies after the target declaration are passed to this function.
    region = Region("Masked.lean", header, MASK.rstrip(), "  ")
    old = header + MASK.rstrip()
    state = SimpleNamespace(
        before=prefix + old, old=old, joint=SimpleNamespace(compact=True)
    )
    base = [
        body.removeprefix(header) + "\n"
        for body, _, _ in Feedback(state, region).tactics()
    ][:3]
    goal = header.split(":= by", 1)[0].rsplit(" : ", 1)[-1]
    names = []
    for group in re.findall(
        r"[({]([a-zA-Z][\w']*(?: +[a-zA-Z][\w']*){0,3})\s*:\s*(?:Option|Array|Vector|Sum|List|ByteArray|String)\b",
        header,
    ):
        for ident in group.split():
            if re.fullmatch(r"[a-zA-Z][A-Za-z0-9_']{0,24}", ident) and re.search(
                r"(?<![\w'])" + re.escape(ident) + r"(?![\w'])", goal
            ):
                names.append(ident)
    extra = []
    if 1 <= len(names) <= 2:
        steps = " <;> ".join("cases " + s for s in names)
        extra = ["  " + steps + " <;> simp\n", "  " + steps + " <;> rfl\n"]
    return {
        "current": base,
        "structural": list(dict.fromkeys([base[0], *extra, *base[1:]]))[:3],
    }


def panel():
    for ns in ("Array", "Option", "Vector", "ByteArray", "String", "Sum"):
        directory = sources.tree("lean") / "src/Init/Data" / ns
        for path in sorted(directory.glob("*.lean")):
            text = path.read_text()
            if len(text) > 46000:
                continue
            pool = []
            for match in DECL.finditer(text):
                prefix = text[: match.start()]
                if (
                    prefix.count("namespace " + ns + "\n") != 1
                    or "end " + ns + "\n" in prefix
                ):
                    continue
                chunk = re.match(r"(?:  [^\n]*\n)+", text[match.end() :])
                if not chunk:
                    continue
                suffix = text[match.end() + len(chunk[0]) :]
                if suffix.lstrip("\n").startswith((" ", "|")):
                    continue
                options = proposals(prefix, match[0])
                if (
                    not options["current"]
                    or options["current"] == options["structural"]
                ):
                    continue
                pool.append(
                    (ns + "." + match[1], prefix + match[0], chunk[0], suffix, options)
                )
            if pool:
                yield ns + "/" + path.stem, min(pool, key=lambda p: F(p[0]))


def plan():
    return {
        "script": F(Path(__file__).read_text()),
        "runtime": F(core.source_hashes()),
        "grader": F(Path(d.r.base.LEAN_GRADE.__code__.co_filename).read_text()),
        "selection": "One by minimum theorem-name SHA per file with different proposals. Compare up to three tries each. Only eligible if original passes and masked fails. No LLM.",
        "items": {key: [item[0], F(item)] for key, item in panel()},
    }


async def run():
    rows = []
    for module, (name, left, original, right, options) in panel():
        case = SimpleNamespace(
            domain="lean",
            suite=name,
            parts=lambda left=left, original=original, right=right: (
                left,
                original,
                MASK,
                right,
            ),
        )
        row = {"module": module, "name": name}
        with TemporaryDirectory() as tmp:
            cache = {}

            async def check(body, case=case, tmp=tmp, cache=cache):
                if body not in cache:
                    result = await d.r.base.LEAN_GRADE(
                        case, body, Path(tmp).resolve(), True
                    )
                    cache[body] = result["ok"]
                return cache[body]

            row["original"] = await check(original)
            row["masked"] = await check(MASK)
            if row["original"] and not row["masked"]:
                for arm, choices in options.items():
                    row[arm] = []
                    for body in choices:
                        passed = await check(body)
                        row[arm].append([body, passed])
                        if passed:
                            break
            rows.append(row)
            print(
                module,
                name,
                row["original"],
                [any(p for _, p in row.get(a, [])) for a in options],
                flush=True,
            )
    core.freeze(HERE / "lean-results.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run"))
    file = HERE / "lean-plan.json"
    if parser.parse_args().action == "freeze":
        core.freeze(file, plan())
        print(len(plan()["items"]))
    else:
        if plan() != json.loads(file.read_text()):
            raise RuntimeError("plan mismatch")
        asyncio.run(run())
