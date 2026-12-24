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

ROOT = run.ROOT / "screened"


CASES = {
    "degree": Fault(
        "networkx",
        "swe",
        "networkx/algorithms/centrality/degree_alg.py",
        "networkx/algorithms/centrality/tests/test_degree_centrality.py",
        "    if len(G) <= 1:\n        return {n: 1 for n in G}\n",
        "    return centrality\n",
        (("s = 1.0 / (len(G) - 1.0)", "s = 1.0 / len(G)"),),
        "The degree_centrality result for nontrivial graphs is too small. Restore normalization by the maximum degree in a simple graph, preserving the existing singleton and multigraph behavior.",
    ),
    "silhouette": Fault(
        "sklearn",
        "ml",
        "sklearn/metrics/cluster/_unsupervised.py",
        "sklearn/metrics/cluster/tests/test_unsupervised.py",
        "    intra_cluster_distances = cluster_distances[intra_index]\n",
        "    return intra_cluster_distances, inter_cluster_distances\n",
        (
            (
                "inter_cluster_distances = cluster_distances.min(axis=1)",
                "inter_cluster_distances = cluster_distances.max(axis=1)",
            ),
        ),
        "In _silhouette_reduce the inter-cluster distance reduction gives invalid silhouette scores. Use the nearest other cluster by mean distance per sample. Preserve the chunk offset, sparse inputs and intra-cluster sums.",
    ),
    "length": Fault(
        "lean",
        "lean",
        "src/Init/Data/List/OfFn.lean",
        "List.length_ofFn",
        "theorem length_ofFn {f : Fin n → α} : (ofFn f).length = n := by\n",
        "\n@[simp, grind =]\nprotected theorem getElem_ofFn",
        (
            (
                "  simp only [ofFn]\n  induction n with\n  | zero => simp\n  | succ n ih => simp [Fin.foldr_succ, ih]\n",
                "  rfl\n",
            ),
        ),
        "Repair the length_ofFn proof in the core library. Use only its existing imports and kernel-checked tactics, keeping all other declarations unchanged.",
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
                target = case / "OfFn.lean"
                target.write_text(left + body + right)
                r = await asyncio.wait_for(
                    verify(ws, "lean:" + case.name + "/OfFn.lean#" + c.suite), 40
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
module=import_module("networkx.algorithms.centrality.degree_alg")
"""
                else:
                    setup += """
import sklearn.metrics.cluster._unsupervised as module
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
                        setup.replace("TARGETS", "['degree_centrality']")
                        + "nx.algorithms.centrality.degree_centrality=nx.degree_centrality=module.degree_centrality\n"
                    )
                else:
                    setup = setup.replace("TARGETS", "['_silhouette_reduce']")
                    setup = setup.replace("fn.decorator_list=[]", "pass")
                setup += """
args=['-q','--tb=short','--disable-warnings','-p','no:cacheprovider',str(loc/'test_regression.py')]
"""
                if not full:
                    subset = (
                        "test_degree_centrality_2"
                        if c.repo == "networkx"
                        else "test_cluster_size_1"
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
        protocol["scripts"]["screened"] = core.fingerprint(Path(__file__).read_text())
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
