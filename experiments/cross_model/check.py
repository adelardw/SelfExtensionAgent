import ast
import asyncio
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_recovery.run import HEADER, P, ev

from .portfolio import Evidence


def check(task, source, hidden=None):
    if ev.validate(P, source):
        return Evidence(False, "Rejected by syntax, import or safety check")
    entry = task["entry"]
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == entry
        for n in ast.parse(source).body
    ):
        return Evidence(False, "Missing function " + entry)
    script = HEADER + "from answer import " + entry + "\n"
    if task["numeric"]:
        script += "import math\nv=solve()\nassert type(v) in (float,int) and math.isfinite(v)\nprint('NUMBER',float(v))\n"
    else:
        script += task["tests"] + "\n"
    if hidden is not None:
        script += hidden + "\n"
    compile(script, "test_entry.py", "exec")
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        (root / "answer.py").write_text(source)
        result = asyncio.run(ev.execute(P, root, script))
    if "timed out" in result["output"].lower():
        raise TimeoutError("verifier")
    if not result["ok"]:
        return Evidence(False, "Failed execution or example assertion")
    if task["numeric"]:
        try:
            (line,) = [
                v for v in result["output"].splitlines() if v.startswith("NUMBER ")
            ]
            value = float(line[7:])
            if math.isfinite(value):
                return Evidence(True, value=value)
        except ValueError:
            pass
        return Evidence(False, "Expected a finite number")
    return Evidence(True)
