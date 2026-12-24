"""Exploratory follow-up. All arms use the existing file-only receipt."""

import asyncio
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import run as r

ROOT = Path(__file__).parent.resolve() / "delivery"
CASES = {
    "degrees": r.FunctionFault(
        "networkx",
        "swe",
        "networkx/classes/function.py",
        "networkx/classes/tests/test_function.py",
        "    counts = ",
        "\n\ndef is_directed(G)",
        (
            ("Counter(d for n, d", "Counter(n for n, d"),
            ("max(counts) + 1", "max(counts)"),
        ),
        "Fix degree_histogram so its indices are total degrees including the largest, zero bins are preserved, and arbitrary node labels work. Keep empty-graph behaviour.",
    ),
    "average": r.FunctionFault(
        "sklearn",
        "ml",
        "sklearn/metrics/cluster/_supervised.py",
        "sklearn/metrics/cluster/tests/test_supervised.py",
        '    if average_method == "min":\n',
        "\n\n@validate_params(",
        (("np.sqrt(U * V)", "np.sqrt(U + V)"), ("np.mean([U, V])", "np.sum([U, V])")),
        "Restore the four standard averaging methods for cluster entropy normalization in _generalized_average. Preserve validation.",
    ),
    "append": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_append",
        "theorem countP_append {l₁ l₂ : List α} : countP p (l₁ ++ l₂) = countP p l₁ + countP p l₂ := by\n",
        "\n@[simp] theorem countP_pos_iff",
        (
            (
                "  simp only [countP_eq_length_filter, filter_append, length_append]",
                "  rfl",
            ),
        ),
        "Restore countP_append in the original prelude using ordinary tactics without admissions.",
    ),
}
SETUP = {
    "networkx": (
        "degree_histogram",
        "from collections import Counter\nimport networkx as nx\n",
    ),
    "sklearn": ("_generalized_average", "import numpy as np\n"),
}
PUBLIC = {
    "networkx": "assert degree_histogram(nx.path_graph(3))==[0,2,1]\n",
    "sklearn": "assert _generalized_average(4.,9.,'geometric')==6.\n",
}
HIDDEN = {
    "networkx": """for kind in (nx.Graph,nx.MultiGraph,nx.DiGraph):
 G=kind()
 assert degree_histogram(G)==reference(G)
 G.add_nodes_from('abcdef')
 for uv in ['aa','ab','ba','ab','bc','df','ff']:
  G.add_edge(*uv)
  assert degree_histogram(G)==reference(G)
""",
    "sklearn": """for method in ('min','max','arithmetic','geometric'):
 for a in [0.,1.,.5,1e-4]:
  for b in [0.,.004,2.,4.]:
   assert abs(_generalized_average(a,b,method)-reference(a,b,method))<1e-12
try:_generalized_average(1.,2.,'bad')
except ValueError:pass
else:raise AssertionError
""",
}
baseline = r.settings


def settings(arm, model):
    return {**baseline(arm, model), "check_receipt": True}


def study():
    stack = ExitStack()
    for k in ("CASES", "ROOT", "PUBLIC", "HIDDEN", "SETUP", "settings"):
        stack.enter_context(patch.object(r, k, globals()[k]))
    stack.enter_context(r.study())
    return stack


def manifest():
    m = r.manifest()
    m["scripts"]["joint_swarm/delivery.py"] = r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = (
        "Exploratory three new targets on reused releases. Same endpoints, same limits, receipts enabled in all arms. No pooling with first trial. No significance claim."
    )
    return m


async def main():
    with study():
        args = sys.argv[1:]
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            await r.repair.controls()
            r.field.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").is_file():
            raise ValueError("prepare first")
        r.field.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await r.repair.score()
            return
        if len(args) == 2 and args[0] in ("0", "1", "2") and args[1] == "--live":
            for job in r.base.jobs(int(args[0])):
                await r.repair.live(*job)
            return
        if args != ["live", "--live"]:
            raise ValueError("prepare, live --live, score")
        if len(list((ROOT.parent / "trial").glob("*-*.json"))) < 30:
            raise ValueError("check remaining budget")
        first = [
            json.loads(p.read_text()) for p in (ROOT.parent / "trial").glob("*-*.json")
        ]
        if (
            sum(x["usage"]["cost"] for x in first) + (36 - len(first) + 18) * 0.009
            > 0.324
        ):
            raise ValueError("budget")

        async def block(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.joint_swarm.delivery",
                str(i),
                "--live",
            )
            return await p.wait()

        if any(await asyncio.gather(*(block(i) for i in range(len(CASES))))):
            raise RuntimeError("incomplete blocks")


if __name__ == "__main__":
    asyncio.run(main())
