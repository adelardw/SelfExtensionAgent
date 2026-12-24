"""Public EvalPlus records. Small diagnostic subsets, not the official evaluator."""

import ast
import json
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.external_plus.cases import SOURCES, example, ranked, records
from experiments.project_compare.evaluate import validate
from src.coding.harness import Workspace
from src.security.integrity import require_integrity


def select():
    tasks = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for name in SOURCES:
            excluded = {r["task_id"] for _, _, r in ranked(name)}
            pool = []
            for r in records(name):
                if (
                    r["task_id"] in excluded
                    or r["atol"]
                    or len(r["base_input"]) < 3
                    or len(r["plus_input"]) < 50
                    or len(r["prompt"]) > 1500
                ):
                    continue
                try:
                    tree = ast.parse(r["prompt"] + r["canonical_solution"])
                    if sum(isinstance(t, ast.FunctionDef) for t in tree.body) != 1:
                        continue
                    if name == "MbppPlus" and example(r) is None:
                        continue
                except SyntaxError:
                    continue
                pool.append((-len(r["canonical_solution"]), r["task_id"], r))
            tasks.update({k.replace("/", "_"): r for _, k, r in sorted(pool)[:12]})
    if len(tasks) != 24:
        raise ValueError("Unexpected corpus")
    return tasks


def inputs(r, full):
    # No exact duplicate of a public input in the supplementary set.
    visible = r["base_input"]
    if not full:
        return visible
    seen = {repr(x) for x in visible}
    return visible + [x for x in r["plus_input"] if repr(x) not in seen]


async def grade(r, source, full=False):
    """Run in a fresh macOS clean room. Only public failure indices leave it."""
    require_integrity()
    if validate(SimpleNamespace(domain="swe", case=""), source):
        return None
    tests = inputs(r, full)
    fn = r["entry_point"]
    assert fn.isidentifier()
    script = f"""import sys, copy, json
sys.path.insert(0,'.')
from attempt import {fn} as actual
from original import {fn} as target
failed=[]
for i,args in enumerate({tests!r}):
    expected=target(*copy.deepcopy(args))
    try:
        if actual(*copy.deepcopy(args)) != expected:
            failed.append(i)
    except Exception:
        failed.append(i)
print('RESULT',json.dumps(failed))
"""
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        (root / "attempt.py").write_text(source)
        (root / "original.py").write_text(r["prompt"] + r["canonical_solution"])
        (root / "score.py").write_text(script)
        ws = Workspace(root, root / ".sea" / "check", {})
        try:
            result = await ws.command(
                [sys.executable, "-I", "-B", "score.py"], timeout=6, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    text = result["output"].strip()
    if (
        "sandbox_apply" in text
        or "sandbox-exec:" in text
        or "Fatal Python error" in text
    ):
        raise RuntimeError("Sandbox unavailable")
    if not result["ok"] or not text.startswith("RESULT ") or text.count("RESULT ") != 1:
        return None
    try:
        bad = json.loads(text[7:])
    except ValueError:
        return None
    if type(bad) != list or any(type(i) != int or not 0 <= i < len(tests) for i in bad):
        return None
    return sorted(set(bad))
