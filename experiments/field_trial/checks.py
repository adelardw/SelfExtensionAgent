"""Fresh offline grading. A model never sees hidden tests or the control answers."""

import asyncio
import os
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.project_compare.evaluate import validate
from experiments.project_compare.run import clean
from src.coding.harness import Workspace
from src.coding.lean import verify
from src.security.integrity import require_integrity

from .sources import DATA


def copy_deps(root):
    # One read-only runtime per case/arm, outside the agent workspace.
    source = DATA / "ml-deps"
    if (source / "sklearn").is_dir():
        shutil.copytree(
            source,
            root / "runtime",
            copy_function=os.link,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    else:
        raise RuntimeError("missing scikit-learn wheels")


async def grade(c, code, hidden, runtime):
    require_integrity()
    lean = c.domain == "lean"
    problem = validate(
        SimpleNamespace(domain="math" if lean else "swe", case=c.repo), code
    )
    if problem:
        return {"ok": False, "output": problem}
    if lean and re.search(
        r"(?i)\b(?:admit|sorryAx|ofReduceBool|run_elab|unsafeCast)\b|\x00",
        code,
    ):
        return {"ok": False, "output": "Use ordinary Lean tactics without admissions."}
    with TemporaryDirectory(dir=runtime) as d:
        path = Path(d).resolve()
        ws = Workspace(runtime, runtime / ".sea" / "logs", {})
        try:
            if lean:
                (runtime / "lean-toolchain").write_text("leanprover/lean4:v4.33.1\n")
                filename = path.name + "/Solution.lean"
                (runtime / filename).write_text(
                    "import Std\nopen Std\n" + c.specification + "\n" + code + "\n"
                )
                r = await asyncio.wait_for(
                    verify(ws, "lean:" + filename + "#projectGoal"), timeout=40
                )
            else:
                (path / "solution.py").write_text(code)
                bootstrap = """import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
sys.path.insert(0,os.path.dirname(__file__))
sys.path.append(os.path.abspath('runtime'))
"""
                (path / "grader.py").write_text(
                    bootstrap
                    + c.public
                    + ("\n" + c.hidden if hidden else "")
                    + "\nprint('FINISHED_TESTS')\n"
                )
                r = await ws.command(
                    [sys.executable, "-I", "-B", path.name + "/grader.py"],
                    timeout=20,
                    clean_room=True,
                )
                if r["ok"] and not r["output"].strip().endswith("FINISHED_TESTS"):
                    r.update(ok=False, output="Test program did not complete.")
        finally:
            ws._scratch.cleanup()
        out = clean(
            r["output"].replace(str(runtime), "ROOT").replace(path.name, "CASE")
        )
        if (
            "sandbox_apply" in out
            or "sandbox-exec:" in out
            or "unavailable offline" in out
        ):
            raise RuntimeError("sandbox unavailable")
        return {"ok": bool(r["ok"]), "output": out[-1300:], "axioms": r.get("axioms")}
