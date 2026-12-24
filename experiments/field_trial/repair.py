"""Repair seeded faults in existing release files. Patches are applied only in fresh copies."""

import argparse
import asyncio
import json
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from src.coding.harness import Workspace
from src.coding.lean import verify
from src.security.integrity import require_integrity

from . import analysis, held, run, sources
from .checks import clean, copy_deps
from .run import ARMS, MODELS, core

ROOT = run.ROOT / "repairs"


@dataclass(frozen=True)
class Fault:
    repo: str
    domain: str
    target: str
    suite: str
    before: str
    after: str
    mutation: tuple
    description: str

    def parts(self):
        ref = (sources.tree(self.repo) / self.target).read_text()
        i = ref.index(self.before) + len(self.before)
        j = ref.index(self.after, i)
        body = ref[i:j]
        broken = body
        for old, new in self.mutation:
            assert broken.count(old) == 1
            broken = broken.replace(old, new, 1)
        return ref[:i], body, broken, ref[j:]

    def goal(self):
        return f"Fix {self.target} in this release. {self.description} Inspect source, then run check public to reproduce the regression before editing. Use edit with one exact old/new span. Only the affected function body may change. Run check public after the fix and finish. Do not edit tests, settings, imports or declarations."


CASES = {
    "frontier": Fault(
        "networkx",
        "swe",
        "networkx/algorithms/dominance.py",
        "networkx/algorithms/tests/test_dominance.py",
        "    idom = nx.immediate_dominators(G, start) | {start: None}\n",
        "    return df\n",
        (
            ("if u == start or len(G.pred[u]) >= 2:", "if len(G.pred[u]) > 1:"),
            ("if v in idom:", "if v in G:"),
        ),
        "The dominance_frontiers implementation mishandles loops through the entry and predecessors from unreachable regions. Preserve semantics for directed multigraphs.",
    ),
    "weights": Fault(
        "sklearn",
        "ml",
        "sklearn/utils/class_weight.py",
        "sklearn/utils/tests/test_class_weight.py",
        "        # Find the weight of each class as present in y.\n",
        "    else:\n        # user-defined dictionary",
        (
            ("recip_freq[le.transform(classes)]", "recip_freq"),
            ("len(le.classes_) * np.bincount(y_ind)", "len(y) * np.bincount(y_ind)"),
        ),
        "Balanced compute_class_weight no longer preserves total sample mass or handles arbitrary label order. Keep the existing validation, custom weights and downstream sample weighting.",
    ),
    "filter": Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_eq_length_filter",
        "theorem countP_eq_length_filter {l : List α} : countP p l = (filter p l).length := by\n",
        "\ngrind_pattern countP_eq_length_filter",
        (
            (
                "  induction l with\n  | nil => rfl\n  | cons x l ih =>\n    if h : p x\n    then rw [countP_cons_of_pos h, ih, filter_cons_of_pos h, length]\n    else rw [countP_cons_of_neg h, ih, filter_cons_of_neg h]\n",
                "  rfl\n",
            ),
        ),
        "Repair just the proof of countP_eq_length_filter without changing the theorem or using admissions. Build the whole file in its original prelude environment.",
    ),
}


def piece(c, text):
    left, _, _, right = c.parts()
    if not text.startswith(left) or not text.endswith(right):
        return ""
    return text[len(left) : -len(right)]


def valid(c, body):
    if not body.strip() or len(body.encode()) > 4096:
        return False
    if c.domain == "lean":
        return all(
            not s.strip() or s.startswith("  ") for s in body.splitlines()
        ) and not re.search(
            r"(?i)\b(sorry|sorryAx|axiom|admit|unsafe|set_option|native_decide|run_tac|run_elab|macro|elab|theorem|instance|example|def|import|end|namespace|initialize|implemented_by)\b|#|@\[",
            body,
        )
    import ast
    import textwrap

    try:
        parsed = ast.parse(textwrap.dedent(body))
    except (SyntaxError, ValueError):
        return False
    return all(
        not isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.Global,
                ast.Nonlocal,
                ast.ClassDef,
                ast.FunctionDef,
            ),
        )
        and not (
            isinstance(node, ast.Name)
            and node.id
            in {
                "exec",
                "eval",
                "open",
                "getattr",
                "globals",
                "compile",
                "__import__",
                "exit",
                "quit",
            }
        )
        and not (isinstance(node, ast.Attribute) and node.attr.startswith("__"))
        for node in ast.walk(parsed)
    )


async def grade(c, body, root, full):
    require_integrity()
    if not valid(c, body):
        return {
            "ok": False,
            "output": "Preserve original declarations. Only fix the indicated body, with no new imports or commands.",
        }
    left, _, _, right = c.parts()
    with TemporaryDirectory(dir=root) as d:
        case = Path(d).resolve()
        ws = Workspace(root, root / ".sea" / "logs", {})
        try:
            if c.domain == "lean":
                (root / "lean-toolchain").write_text("leanprover/lean4:v4.33.1\n")
                target = case / "Count.lean"
                target.write_text(left + body + right)
                r = await asyncio.wait_for(
                    verify(ws, "lean:" + case.name + "/Count.lean#" + c.suite), 40
                )
            else:
                test = (sources.tree(c.repo) / c.suite).read_text()
                (case / "test_regression.py").write_text(test)
                (case / "candidate.py").write_text(left + body + right)
                setup = """import sys,os
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
sys.path.append(os.path.abspath('runtime'))
import pytest
loc=Path(__file__).parent
"""
                if c.repo == "networkx":
                    setup += """
import networkx as nx
import networkx.algorithms.dominance as module
"""
                else:
                    setup += """
import sklearn.utils.class_weight as module
"""
                # Replace only the tested public callable(s) from the release module.
                setup += """
import ast
tree=ast.parse((loc/'candidate.py').read_text())
for fn in tree.body:
 if isinstance(fn,ast.FunctionDef) and fn.name in TARGETS:
  fn.decorator_list=fn.decorator_list[:1]
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'candidate.py','exec'),module.__dict__)
"""
                if c.repo == "networkx":
                    setup = (
                        setup.replace("TARGETS", "['dominance_frontiers']")
                        + "nx.dominance_frontiers=module.dominance_frontiers\n"
                    )
                else:
                    setup = setup.replace("TARGETS", "['compute_class_weight']")
                    setup = setup.replace(
                        "fn.decorator_list=fn.decorator_list[:1]", "pass"
                    )
                setup += """
args=['-q','--tb=short','--disable-warnings','-p','no:cacheprovider',str(loc/'test_regression.py')]
"""
                if not full:
                    subset = (
                        "singleton or unreachable"
                        if c.repo == "networkx"
                        else "balanced_unordered"
                    )
                    setup += f"args+=['-k',{subset!r}]\n"
                setup += "assert pytest.main(args)==0\nprint('SUITE_COMPLETE')\n"
                (case / "entry.py").write_text(setup)
                r = await ws.command(
                    [sys.executable, "-I", "-B", case.name + "/entry.py"],
                    timeout=30,
                    clean_room=True,
                )
                if r["ok"] and not r["output"].strip().endswith("SUITE_COMPLETE"):
                    r["ok"] = False
        finally:
            ws._scratch.cleanup()
        out = clean(r["output"].replace(str(root), "ROOT").replace(case.name, "CASE"))
        if (
            "sandbox_apply" in out
            or "sandbox-exec:" in out
            or "unavailable offline" in out
        ):
            raise RuntimeError("sandbox unavailable")
        return {"ok": bool(r["ok"]), "output": out[-1300:]}


class Lab(core.Lab):
    # The only admissible verifier here is public, which already invokes
    # lean with the fixed theorem and pinned toolchain for the Lean case.
    verifier_tools = Workspace.verifier_tools - {"probe"}

    async def overview(self):
        return {
            "paths": [self.project.target],
            "writable": [self.project.target],
        }

    async def preview_candidate(self, name, path, source, *, expected=None):
        if (
            name != "public"
            or path != self.project.target
            or (expected and self.file_digest(path) != expected)
        ):
            raise ValueError("invalid preview")
        self.activity["checks"] += 1
        return await grade(
            self.project, piece(self.project, source), self.runtime, False
        )

    async def execute(self, name, args, readonly=False):
        if name == "write":
            return {"ok": False, "output": "Use edit on the existing file."}
        r = await super().execute(name, args, readonly)
        self.activity[name if r.get("ok") else "failed_" + name] += 1
        return r


def settings(arm, model):
    return {
        **run.settings(arm, model),
        "bounded_build": False,
        "source_prefetch_bytes": 4800,
    }


def path_for(name, model, arm):
    return ROOT / f"{name}-{MODELS.index(model)}-{arm}.json"


async def live(name, model_id, arm):
    c = CASES[name]
    path = path_for(name, model_id, arm)
    if path.exists():
        return
    with TemporaryDirectory() as d, core.run_context.request_scope(path.stem, "trial"):
        tmp = Path(d).resolve()
        runtime = tmp / "checks"
        runtime.mkdir()
        if c.domain == "ml":
            copy_deps(runtime)
        folder = tmp / "release"
        shutil.copytree(sources.tree(c.repo), folder)
        if c.domain != "lean":
            # Never include the complete held-out suite in agent-visible files.
            (folder / c.suite).unlink()
        target = folder / c.target
        left, _, broken, right = c.parts()
        target.write_text(left + broken + right)
        core.hitl.set_work_mode("auto")
        cfg = settings(arm, model_id)
        model = run.Model(cfg, asyncio.Semaphore(2))
        activity = Counter()

        def factory(*args):
            ws = Lab(*args)
            ws.project = c
            ws.runtime = runtime
            ws.activity = activity
            return ws

        engine = core.CodingHarness(
            folder,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt="Repair the defect in the existing release module. Use a single exact edit after reproducing the failure with check public. No new files or external actions. Always run check public on the final revision.",
        )
        path.with_suffix(".started").touch(exist_ok=False)
        start = monotonic()
        result = {}
        error = ""
        try:
            result = await engine.run(c.goal(), session_id="solve", reasoning="auto")
        except Exception as exc:  # noqa: BLE001 - record exception types, never prompts
            error = type(exc).__name__
        u = model.usage()
        row = {
            "case": name,
            "arm": arm,
            "model": model_id,
            "domain": c.domain,
            "activity": dict(activity),
            "answer": piece(c, target.read_text()),
            "status": result.get("status", error),
            "stop": result.get("completion", {}).get("state", error),
            "public": "public" in engine.workspace.passed,
            "seconds": round(monotonic() - start, 3),
            "usage": {
                k: u[k]
                for k in (
                    "tokens",
                    "calls",
                    "failed_requests",
                    "cost",
                    "model",
                    "cost_estimated",
                    "truncated_outputs",
                    "endpoints_used",
                )
            },
            "actors": model.admissions,
            "events": result.get("swarm_search", []),
            "problems": model.problems,
        }
        core.guard_text(json.dumps(row))
        core.freeze(path, row)
        print(path.stem, row["status"], row["public"], len(row["actors"]), flush=True)


async def controls():
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        copy_deps(root)
        for k, c in CASES.items():
            _, original, broken, _ = c.parts()
            for body, expected, full in [
                (original, True, True),
                (broken, False, False),
                (broken, False, True),
            ]:
                result = await grade(c, body, root, full)
                print(
                    k,
                    expected,
                    full,
                    result["ok"],
                    result["output"][-145:] if expected else "",
                    flush=True,
                )
                if result["ok"] != expected:
                    raise RuntimeError(result["output"][-700:])


async def score():
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        copy_deps(root)
        results = []
        for i in range(len(CASES)):
            for name, m, a in run.jobs(i):
                row = json.loads(path_for(name, m, a).read_text())
                assert (row["case"], row["model"], row["arm"]) == (name, m, a)
                c = CASES[name]
                g = await grade(c, row["answer"], root, True)
                ok = (
                    g["ok"]
                    and row["status"] == "done"
                    and row["public"]
                    and analysis.within(row)
                )
                results.append(
                    {
                        "case": name,
                        "model": m,
                        "arm": a,
                        "ok": ok,
                        "artifact": g["ok"],
                        "public": row["public"],
                        "domain": c.domain,
                        "hash": core.fingerprint(row),
                        "cost": row["usage"]["cost"],
                        "tokens": row["usage"]["tokens"],
                        "workers": len(set(row["actors"]) - {"main"}),
                        "stop": row["stop"],
                        "over_budget": not analysis.within(row),
                    }
                )
                print(name, m, a, ok, g["ok"], flush=True)
        core.freeze(
            ROOT / "scores.json",
            {
                "rows": results,
                "paired": {a: analysis.compare(results, a) for a in ARMS[:2]},
            },
        )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (
        patch.dict(sources.SOURCES, held.EXTRA),
        patch.dict(run.CASES, CASES, clear=True),
    ):
        if args.action == "prepare":
            for key in ("networkx", "sklearn", "lean"):
                print(key, sources.prepare(key))
            await controls()
        elif not (ROOT / "manifest.json").exists():
            parser.error("prepare first")
        protocol = run.manifest()
        protocol["scripts"]["repair"] = core.fingerprint(Path(__file__).read_text())
        protocol["scripts"]["analysis"] = core.fingerprint(
            Path(analysis.__file__).read_text()
        )
        protocol["config"] = {m: {a: settings(a, m) for a in ARMS} for m in MODELS}
        protocol["prompt"] = (
            "Same repair instructions, see hashed repair.py. Public subset, then whole module suite."
        )
        core.freeze(ROOT / "manifest.json", protocol)
        if args.action == "score":
            await score()
        elif args.action != "prepare":
            if not args.live:
                parser.error("pass --live for paid calls")
            i, j = divmod(int(args.action), 3)
            for job in list(run.jobs(i))[3 * j : 3 * j + 3]:
                await live(*job)


if __name__ == "__main__":
    asyncio.run(main())
