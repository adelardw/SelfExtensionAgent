"""Fresh offline process with a clean environment. Return only check status."""

import ast
import asyncio
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent

from experiments.field_trial.checks import copy_deps
from experiments.field_trial.repair import valid
from src.coding.harness import Workspace
from src.security.integrity import require_integrity

from .cases import CASES

PRELUDE = """import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
sys.path.append(os.path.abspath('runtime'))
from contextlib import contextmanager
@contextmanager
def raises(expected):
    try:
        yield
    except expected:
        return
    raise AssertionError('missing exception')
"""
DRIVER = """
errors={}
for i,test in enumerate(tests):
    try:
        exec(test,dict(globals()))
    except Exception as exc:
        errors[str(i)]=type(exc).__name__
print('VERDICT '+json.dumps(errors))
"""


@contextmanager
def runtime():
    require_integrity()
    with TemporaryDirectory() as d:
        path = Path(d).resolve()
        copy_deps(path)
        yield path


def problem(c, body):
    if not valid(c, body):
        return "InvalidBody"
    try:
        tree = ast.parse(body)
        compile(c.code()[0] + "\n" + indent(body, "    "), "candidate", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return "InvalidBody"
    for n in ast.walk(tree):
        if isinstance(n, (ast.Name, ast.Attribute)):
            key = n.id if isinstance(n, ast.Name) else n.attr
            if key.startswith("__") or key in {
                c.name,
                "is_valid_tree_degree_sequence",
                "sys",
                "os",
                "locals",
                "vars",
                "setattr",
                "delattr",
                "builtins",
                "input",
                "print",
                "help",
                "breakpoint",
                "exec",
                "write",
                "load",
                "save",
                "fromfile",
                "tofile",
                "filterwarnings",
                "simplefilter",
                "tests",
                "errors",
            }:
                return "ForbiddenReference"
        if isinstance(n, (ast.AsyncFunctionDef, ast.Assert)):
            return "ForbiddenStatement"
    return None


async def grade(root, c, body, *, fixed=False, hidden=False, debug=False):
    tests = c.public + (c.hidden if hidden else ())

    def fail(reason):
        return {str(i): reason for i in range(len(tests))}

    if not fixed:
        issue = problem(c, body)
        if issue:
            return fail(issue)
    extra = ""
    if fixed and c.name == "root_mean_squared_log_error":
        extra = "from sklearn.utils._array_api import get_namespace\nfrom sklearn.metrics._regression import _check_reg_targets_with_floating_dtype\n"
    program = (
        PRELUDE
        + c.imports
        + extra
        + c.code(fixed)[0]
        + "\n"
        + indent(body, "    ")
        + "\nf="
        + c.name
        + "\ntests="
        + repr(tests)
        + "\n"
        + DRIVER
    )
    with TemporaryDirectory(dir=root) as d:
        p = Path(d) / "check.py"
        p.write_text(program)
        ws = Workspace(root, root / ".sea" / "logs", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", p.relative_to(root).as_posix()],
                timeout=15,
                clean_room=True,
            )
        finally:
            ws._scratch.cleanup()
    output = r["output"].strip()
    if not r["ok"] or not re.fullmatch(r"VERDICT \{[^\n]*\}", output):
        if debug:
            print(output[-450:].replace(str(root), "ROOT"))
        if "sandbox" in output.lower() or "ModuleNotFoundError" in output:
            raise RuntimeError("offline evaluator unavailable")
        return fail("ProcessFailure")
    result = json.loads(output[8:])
    if type(result) is not dict or any(
        k not in {str(i) for i in range(len(tests))}
        or not re.fullmatch("[A-Za-z_]{1,60}", v)
        for k, v in result.items()
    ):
        return fail("InvalidReport")
    return result


async def controls(root):
    table = {}
    for k, c in CASES.items():
        old = await grade(root, c, c.code()[1], hidden=True, debug=True)
        fixed = await grade(
            root, c, c.code(True)[1], fixed=True, hidden=True, debug=True
        )
        table[k] = {
            "old": old,
            "fixed": fixed,
            "public": len(c.public),
            "hidden": len(c.hidden),
        }
        print(k, table[k], flush=True)
    if any(
        v["fixed"]
        or not any(int(i) < v["public"] for i in v["old"])
        or "ProcessFailure" in v["old"].values()
        or problem(CASES[k], CASES[k].code()[1])
        for k, v in table.items()
    ):
        raise RuntimeError("Invalid controls")
    return table


if __name__ == "__main__":
    with runtime() as root:
        asyncio.run(controls(root))
