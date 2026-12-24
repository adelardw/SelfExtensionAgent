"""Repair seeded faults in existing release files. Patches are applied only in fresh copies."""

import argparse
import asyncio
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.coding.harness import Workspace
from src.coding.lean import verify
from src.security.integrity import require_integrity

from . import analysis, held, repair, run, sources
from .checks import clean
from .repair import Fault, valid
from .run import ARMS, MODELS, core

ROOT = run.ROOT / "challenge"


CASES = {
    "harmonic": Fault(
        "networkx",
        "swe",
        "networkx/algorithms/centrality/harmonic.py",
        "networkx/algorithms/centrality/tests/test_harmonic_centrality.py",
        "    centrality = {u: 0 for u in nbunch}\n",
        "    return centrality\n",
        (("centrality[v if transposed else u] += 1 / d_uv", "centrality[u] += d_uv"),),
        "The harmonic_centrality scores for weighted paths and directed node subsets are wrong. Restore reciprocal shortest-distance contributions to the requested nodes. Keep the smaller-set optimization and zero-distance behavior.",
    ),
    "bicluster": Fault(
        "sklearn",
        "ml",
        "sklearn/metrics/cluster/_bicluster.py",
        "sklearn/metrics/cluster/tests/test_bicluster.py",
        "    matrix = _pairwise_similarity(a, b, similarity)\n",
        "    n_a = len(a[0])\n",
        (("linear_sum_assignment(1.0 - matrix)", "linear_sum_assignment(matrix)"),),
        "The consensus_score implementation now penalizes good bicluster correspondences. Restore optimal one-to-one pairing to maximize total similarity, also for unequal numbers of biclusters. Keep the public API and normalization.",
    ),
    "zip": Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Zip.lean",
        "List.zipWith_comm_of_comm",
        "    zipWith f l l' = zipWith f l' l := by\n",
        "\n@[simp]\ntheorem zipWith_self",
        (("  rw [zipWith_comm]\n  simp only [comm]\n", "  rfl\n"),),
        "Repair the proof of zipWith_comm_of_comm using its commutativity hypothesis. Keep the theorem statement, all other declarations and imports fixed. Use kernel-checked tactics only.",
    ),
}


def settings(arm, model):
    return {**base_settings(arm, model), "reproduce_first": True}


base_settings = repair.settings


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
                target = case / "Zip.lean"
                target.write_text(left + body + right)
                r = await asyncio.wait_for(
                    verify(ws, "lean:" + case.name + "/Zip.lean#" + c.suite), 40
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
from importlib import import_module
module=import_module("networkx.algorithms.centrality.harmonic")
"""
                else:
                    setup += """
import sklearn.metrics.cluster._bicluster as module
import sklearn.metrics
"""
                # Replace only the tested public callable(s) from the release module.
                setup += """
import ast
tree=ast.parse((loc/'candidate.py').read_text())
for fn in tree.body:
 if isinstance(fn,ast.FunctionDef) and fn.name in TARGETS:
  fn.decorator_list=[]
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'candidate.py','exec'),module.__dict__)
"""
                if c.repo == "networkx":
                    setup = (
                        setup.replace("TARGETS", "['harmonic_centrality']")
                        + "nx.algorithms.centrality.harmonic_centrality=nx.harmonic_centrality=module.harmonic_centrality\n"
                    )
                else:
                    setup = (
                        setup.replace("TARGETS", "['consensus_score']")
                        + "sklearn.metrics.consensus_score=module.consensus_score\n"
                    )
                    setup = setup.replace("fn.decorator_list=[]", "pass")
                setup += """
args=['-q','--tb=short','--disable-warnings','-p','no:cacheprovider',str(loc/'test_regression.py')]
"""
                if not full:
                    subset = (
                        "subset"
                        if c.repo == "networkx"
                        else "test_consensus_score and not issue"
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


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (
        patch.dict(sources.SOURCES, held.EXTRA),
        patch.dict(repair.CASES, CASES, clear=True),
        patch.object(repair, "ROOT", ROOT),
        patch.object(repair, "settings", settings),
        patch.object(repair, "grade", grade),
        patch.dict(run.CASES, CASES, clear=True),
    ):
        if args.action == "prepare":
            for key in ("networkx", "sklearn", "lean"):
                print(key, sources.prepare(key))
            await repair.controls()
        elif not (ROOT / "manifest.json").exists():
            parser.error("prepare first")
        protocol = run.manifest()
        protocol["scripts"]["repair"] = core.fingerprint(
            Path(repair.__file__).read_text()
        )
        protocol["scripts"]["repair_followup"] = core.fingerprint(
            Path(__file__).read_text()
        )
        protocol["scripts"]["analysis"] = core.fingerprint(
            Path(analysis.__file__).read_text()
        )
        protocol["config"] = {m: {a: settings(a, m) for a in ARMS} for m in MODELS}
        protocol["prompt"] = (
            "Same repair instructions, see hashed repair.py. Public subset, then whole module suite."
        )
        core.freeze(ROOT / "manifest.json", protocol)
        if args.action == "score":
            await repair.score()
        elif args.action != "prepare":
            if not args.live:
                parser.error("pass --live for paid calls")
            i, j = divmod(int(args.action), 3)
            for job in list(run.jobs(i))[3 * j : 3 * j + 3]:
                await repair.live(*job)


if __name__ == "__main__":
    asyncio.run(main())
