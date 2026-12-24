"""Exploratory sensor. Reverse literal dict construction in public calls.

Compare both orders on controlled inputs. Keep the existing assertion and
reject the proposed new test if it disagrees with the original implementation.
Do not install into the live or held-out suites.
"""

import ast
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .run import CASES, SUITES, d, inputs, r
from .sensors import separate


def proposals(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for arg in node.args:
            if not isinstance(arg, ast.Dict) or len(arg.keys) < 2:
                continue
            try:
                if len(ast.literal_eval(arg)) != len(arg.keys):
                    continue
            except (TypeError, ValueError):
                continue
            arg.keys.reverse()
            arg.values.reverse()
            text = ast.unparse(tree)
            arg.keys.reverse()
            arg.values.reverse()
            yield text


async def main():
    report = {}
    with inputs(), d.study(), TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        r.repair.copy_deps(root)
        for name, c in CASES.items():
            if c.domain == "lean":
                continue
            suite = next(s for s in SUITES if name in s.CASES)
            public = suite.PUBLIC[c.repo]
            new = {
                f"{label}-order-{i}": text
                for label, src in public.items()
                for i, text in enumerate(proposals(src))
            }
            if not new:
                continue
            _, original, broken, _ = c.parts()
            bodies = [
                original,
                *(original.replace(a, b, 1) for a, b in c.mutation),
                broken,
            ]
            with patch.dict(public, new):
                rows = [
                    (await r.repair.grade(c, s, root, False))["case_outcomes"]
                    for s in bodies
                ]
            valid = [k for k in new if rows[0][k]]
            before = [{k: row[k] for k in public} for row in rows]
            after = [{k: row[k] for k in (*public, *valid)} for row in rows]
            report[name] = {
                "proposed": new,
                "accepted": valid,
                "before": separate(before)["indistinguishable"],
                "after": separate(after)["indistinguishable"],
                "outcomes": after,
            }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
