"""Exploratory offline differential probes. Never mutate the frozen grades."""

import ast
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .run import DATA, PUBLIC, base, d, inputs, r, tasks


def proposals(c):
    """Inputs come from the public calls and damaged code, never the hidden tests."""
    left, _, broken, right = c.parts()
    (fn,) = [
        n
        for n in ast.parse(left + broken + right).body
        if isinstance(n, ast.FunctionDef) and n.name == c.before
    ]
    args = fn.args
    positional = [n.arg for n in args.args]
    defaults = dict(
        zip(
            positional[len(positional) - len(args.defaults) :],
            args.defaults,
            strict=True,
        )
    )
    defaults.update(
        {a.arg: v for a, v in zip(args.kwonlyargs, args.kw_defaults, strict=True) if v}
    )
    options = {}
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Compare)
            and isinstance(n.left, ast.Name)
            and n.left.id in defaults
            and len(n.comparators) == 1
            and isinstance(n.comparators[0], ast.Constant)
            and isinstance(n.comparators[0].value, str)
        ):
            options.setdefault(n.left.id, set()).add(n.comparators[0].value)
    calls = []
    for src in PUBLIC[c.repo].values():
        for call in ast.walk(ast.parse(src)):
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != fn.name
            ):
                continue
            try:
                vals = [ast.literal_eval(a) for a in call.args]
            except ValueError:
                continue
            calls.append(vals)
    for vals in calls:
        supplied = dict(zip(positional, vals, strict=False))
        for key, values in options.items():
            for value in [*sorted(values), "__invalid__"]:
                payload = {**supplied, key: value}
                yield "enum", payload
        for key, node in defaults.items():
            if isinstance(node, ast.Constant) and isinstance(node.value, bool):
                yield "toggle", {**supplied, key: not node.value}
        vectors = [
            v
            for v in vals
            if type(v) is list and v and all(type(x) in (float, int) for x in v)
        ]
        if len(vectors) >= 2 and len({len(v) for v in vectors}) == 1:
            lifted = {
                k: [v, v[::-1]] if type(v) is list else v for k, v in supplied.items()
            }
            for key, node in defaults.items():
                if (
                    isinstance(node, ast.Constant)
                    and type(node.value) is int
                    and node.value == 0
                ):
                    for alt in (0, 1, None):
                        yield "rank", {**lifted, key: alt}
                    yield "broadcast", {**lifted, positional[1]: 1, key: 1}


def panel(c, *, stream=False):
    cases = {}
    for method, payload in proposals(c):
        cases.setdefault((repr(payload), False), method)
        if (
            stream
            and method == "enum"
            and isinstance(next(iter(payload.values())), (str, list, tuple))
        ):
            cases.setdefault((repr(payload), True), "one_shot")
    if not cases:
        return None
    # Compare values and shapes directly. No candidate code in the test generator.
    return (
        f"""
def _value(x):
 if isinstance(x,tuple):return tuple(_value(y) for y in x)
 if hasattr(x,'tolist'):return (x.shape,x.tolist())
 return x
def _observe(f,kwargs,once):
 if once:
  first=next(iter(kwargs))
  kwargs[first]=iter(kwargs[first])
 try:
  result=f(**kwargs)
  if hasattr(result,'__next__'):result=list(result)
  return ('ok',_value(result))
 except Exception as e:return ('err',type(e).__name__)
for payload,once in {[(ast.literal_eval(text), flag) for text, flag in cases]!r}:
 import copy
 assert _observe({c.before},copy.deepcopy(payload),once)==_observe(reference,copy.deepcopy(payload),once)
""",
        Counter(cases.values()),
    )


async def main():
    report = {}
    with inputs(), d.study(), TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        r.repair.copy_deps(root)
        for key, c in tasks.CASES.items():
            if c.domain == "lean":
                continue
            checks = panel(c, stream=sys.argv[1:] == ["--stream"])
            counts = Counter()
            cache = {}
            if checks:
                test, methods = checks
                # Require the pristine control to pass the generated suite.
                with patch.dict(base.HIDDEN, {c.repo: test}):
                    assert (await r.repair.grade(c, c.parts()[1], root, True))["ok"]
            for study in ("case_witness", "subject_repair"):
                folder = DATA.parents[1] / study / "trial"
                for row in json.loads((folder / "scores.json").read_text())["rows"]:
                    if row["case"][:-1] != key or not row["public"]:
                        continue
                    submission = json.loads(
                        (
                            folder
                            / r.repair.path_for(
                                row["case"], row["model"], row["arm"]
                            ).name
                        ).read_text()
                    )
                    if r.field.core.fingerprint(submission) != row["hash"]:
                        raise ValueError("answer drift")
                    body = submission["answer"]
                    counts["public"] += 1
                    counts["misses"] += not row["artifact"]
                    if not checks:
                        continue
                    if body not in cache:
                        with patch.dict(base.HIDDEN, {c.repo: test}):
                            result = await r.repair.grade(c, body, root, True)
                        if result.get("timed_out"):
                            raise ValueError("interrupted")
                        cache[body] = result["ok"]
                    counts["flagged"] += not cache[body]
                    counts["flagged_misses"] += not cache[body] and not row["artifact"]
                    counts["flagged_passes"] += not cache[body] and row["artifact"]
            report[key] = {
                "probes": dict(methods) if checks else {},
                "unique_checked": len(cache),
                **counts,
            }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
