"""Diagnostic A/B. Match the editable region to the specified Python function body."""

import ast
import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import releases as base
from .releases import Fault, field, jobs, repair, sources

ROOT = Path(__file__).parent.resolve() / "scope"
ARMS = ("solo", "span", "recursive")


class FunctionFault(Fault):
    def parts(self):
        left, original, broken, right = super().parts()
        clean = left + original + right
        lines = clean.splitlines(keepends=True)
        (fn,) = [
            node
            for node in ast.parse(clean).body
            if isinstance(node, ast.FunctionDef)
            and self.before in "".join(lines[node.lineno - 1 : node.end_lineno])
        ]
        first = fn.body[int(ast.get_docstring(fn) is not None)].lineno
        start = sum(map(len, lines[: first - 1]))
        stop = sum(map(len, lines[: fn.end_lineno]))
        if not (start <= len(left) and len(left) + len(original.rstrip()) <= stop):
            raise ValueError("uncontained fault")
        body = clean[start:stop]
        damaged = body
        for a, b in self.mutation:
            if damaged.count(a) != 1:
                raise ValueError("ambiguous fault")
            damaged = damaged.replace(a, b)
        if clean[:start] + damaged + clean[stop:] != left + broken + right:
            raise ValueError("different initial file")
        return clean[:start], body, damaged, clean[stop:]


CASES = {
    k: FunctionFault(**vars(c)) for k, c in base.CASES.items() if c.domain != "lean"
}
_baseline = base.settings


def settings(arm, model):
    return {
        **_baseline("solo" if arm == "solo" else "recursive", model),
        "repair_paging": True,
        "repair_body": arm != "span",
    }


def study():
    stack = ExitStack()
    for k, v in (
        ("ROOT", ROOT),
        ("ARMS", ARMS),
        ("CASES", CASES),
        ("settings", settings),
    ):
        stack.enter_context(patch.object(base, k, v))
    stack.enter_context(base.study())
    return stack


def manifest():
    frozen = base.manifest()
    frozen["scripts"]["external_plus/scope.py"] = field.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Repeated Python repairs under entire body contract. Only repair_body changes between recursive arms. Exploratory, no exclusions or pooling."
    )
    return frozen


async def controls():
    from tempfile import TemporaryDirectory

    from .releases import grade

    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        repair.copy_deps(root)
        for key, c in CASES.items():
            left, body, _, right = c.parts()
            original = Fault(**vars(c))
            # Deleting a comment has identical executable AST.
            line = next(s for s in body.splitlines() if "#" in s)
            modified = body.replace(line, line.split("#")[0].rstrip(), 1)
            assert ast.dump(ast.parse(left + modified + right)) == ast.dump(
                ast.parse(left + body + right)
            )
            assert not repair.piece(original, left + modified + right)
            assert repair.piece(c, left + modified + right) == modified
            assert not repair.piece(c, "# outside\n" + left + modified + right)
            assert (await grade(c, modified, root, True))["ok"]
            print(key, "comment controls passed", flush=True)


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                print(c.repo, sources.prepare(c.repo), flush=True)
            await repair.controls()
            await controls()
            field.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").is_file():
            raise ValueError("prepare first")
        field.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await repair.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("--live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.external_plus.scope",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(4)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(4)):
            for job in [j for i in range(len(CASES)) for j in jobs(i)][
                int(args[0]) :: 4
            ]:
                await repair.live(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
