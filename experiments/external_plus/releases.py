"""Fresh seeded failures with preserved upstream test files and theorem statements."""

import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial import analysis, held, repair, sources
from experiments.field_trial import run as field
from experiments.field_trial.repair import Fault, valid
from src.coding.harness import Workspace
from src.security.integrity import require_integrity

from . import run as pilot

ROOT = Path(__file__).resolve().parent / "releases"
ARMS = ("solo", "no_recovery", "recursive")
MODELS = pilot.MODELS
CASES = {
    "longest": Fault(
        "networkx",
        "swe",
        "networkx/algorithms/dag.py",
        "networkx/algorithms/tests/test_dag.py",
        "    dist = {}  # stores {v : (length, u)}\n",
        "    u = None\n    v = max(dist,",
        (
            ("max(data.values(),", "min(data.values(),"),
            ("maxu if maxu[0] >= 0 else (0, v)", "maxu"),
        ),
        "dag_longest_path selects suboptimal weighted paths when a prefix costs more than it contributes or parallel edges have distinct weights. Preserve order and unorderable node support.",
    ),
    "adjusted": Fault(
        "sklearn",
        "ml",
        "sklearn/metrics/cluster/_supervised.py",
        "sklearn/metrics/cluster/tests/test_supervised.py",
        "    (tn, fp), (fn, tp) = pair_confusion_matrix(labels_true, labels_pred)\n    # convert to Python integer types, to avoid overflow or underflow\n",
        "\n\n@validate_params(",
        (
            ("int(tn), int(fp), int(fn), int(tp)", "tn, fp, fn, tp"),
            ("tp * tn - fn * fp", "tp * tn + fn * fp"),
        ),
        "adjusted_rand_score gives incorrect chance correction for partially matching clusters, and breaks on large datasets. Respect degenerate inputs and preserve the API.",
    ),
    "filtermap": Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_filterMap",
        "    countP p (filterMap f l) = countP (fun a => ((f a).map p).getD false) l := by\n",
        "\n@[simp] theorem countP_flatten",
        (
            (
                "  simp only [countP_eq_length_filter, filter_filterMap, ← filterMap_eq_filter]\n  simp only [length_filterMap_eq_countP]\n  congr\n  ext a\n  cases h : f a <;> simp_all [Option.isSome_filter]\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of countP_filterMap in the original prelude using existing imports only. Keep the statement fixed, no admissions.",
    ),
}

LEAN_GRADE = repair.grade
DRIVER = """import os,sys,ast
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
sys.path.append(os.path.abspath('runtime'))
import pytest
loc=Path(__file__).parent
if library=='networkx':
 import networkx as nx
 import networkx.algorithms.dag as module
 target='dag_longest_path'
else:
 import sklearn.metrics.cluster._supervised as module
 import sklearn.metrics.cluster as cluster
 target='adjusted_rand_score'
tree=ast.parse((loc/'candidate.py').read_text())
fn,=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==target]
if library=='networkx':
 fn.decorator_list=fn.decorator_list[:1]
exec(compile(ast.Module(body=[fn],type_ignores=[]),'candidate.py','exec'),module.__dict__)
if library=='networkx':
 nx.algorithms.dag_longest_path=nx.dag_longest_path=module.dag_longest_path
else:
 cluster.adjusted_rand_score=module.adjusted_rand_score
args=['-q','--tb=short','--disable-warnings','-p','no:cacheprovider',str(loc/'test_regression.py')]
if not full:
 args+=['-k','TestDagLongestPath and test_weighted' if library=='networkx' else 'test_non_consecutive_labels']
assert pytest.main(args)==0
print('SUITE_COMPLETE')
"""


async def grade(c, body, root, full):
    require_integrity()
    if c.domain == "lean":
        return await LEAN_GRADE(c, body, root, full)
    if not valid(c, body):
        return {
            "ok": False,
            "output": "Only change the body, without imports or new declarations.",
        }
    left, _, _, right = c.parts()
    with TemporaryDirectory(dir=root) as d:
        case = Path(d).resolve()
        (case / "test_regression.py").write_bytes(
            (sources.tree(c.repo) / c.suite).read_bytes()
        )
        (case / "candidate.py").write_text(left + body + right)
        (case / "entry.py").write_text(f"library={c.repo!r}\nfull={full!r}\n" + DRIVER)
        ws = Workspace(root, root / ".sea" / "logs", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", case.name + "/entry.py"],
                timeout=35,
                clean_room=True,
            )
        finally:
            ws._scratch.cleanup()
        out = repair.clean(
            r["output"].replace(str(root), "ROOT").replace(case.name, "CASE")
        )
        if "sandbox_apply" in out or "sandbox-exec:" in out:
            raise RuntimeError("sandbox unavailable")
        return {
            "ok": bool(r["ok"] and out.strip().endswith("SUITE_COMPLETE")),
            "output": out[-1300:],
        }


def settings(a, m):
    cfg = pilot.settings("solo" if a == "solo" else "recursive", m)
    return {
        **cfg,
        "bounded_build": False,
        "reproduce_first": True,
        "check_receipt": False,
        "source_prefetch_bytes": 4800,
        "swarm_recovery": a != "no_recovery",
        "swarm_joint": False,
    }


def jobs(index):
    name = list(CASES)[index]
    for k in range(len(ARMS)):
        for j, m in enumerate(MODELS):
            yield name, m, ARMS[(index + j + k) % len(ARMS)]


def study():
    stack = ExitStack()
    stack.enter_context(patch.dict(sources.SOURCES, held.EXTRA))
    for module in (repair, field, analysis):
        for k, v in (
            ("CASES", CASES),
            ("ARMS", ARMS),
            ("MODELS", MODELS),
            ("settings", settings),
        ):
            stack.enter_context(patch.object(module, k, v))
    for module, k, v in [
        (repair, "ROOT", ROOT),
        (repair, "grade", grade),
        (field, "jobs", jobs),
    ]:
        stack.enter_context(patch.object(module, k, v))
    return stack


def manifest():
    frozen = field.manifest()
    frozen["prompt"] = (
        "Single body repair. See pinned repair.py. Masked test file or Lean full kernel check."
    )
    frozen["criterion"] = (
        "Exploratory only. Three clusters. No repeats, no exclusions. Recovery toggle within recursive arms."
    )
    for f in (
        Path(__file__),
        Path(pilot.__file__),
        Path(repair.__file__),
        Path(analysis.__file__),
        Path(sources.__file__),
    ):
        frozen["scripts"][str(f.relative_to(ROOT.parents[1]))] = field.core.fingerprint(
            f.read_text()
        )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                print(c.repo, sources.prepare(c.repo), flush=True)
            await repair.controls()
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
                    "experiments.external_plus.releases",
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
