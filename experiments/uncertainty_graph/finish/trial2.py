"""Follow-up. Freeze a conservative policy and keep the first series intact."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.collective_runtime.audit import undo
from experiments.uncertainty_graph import trial as first

p = first.p
OUT = Path(__file__).parent / "runs"
NEW = {
    "mergecost": {
        "task": """Implement two Python modules. In inversions.py implement moves(xs) returning the minimum number of adjacent swaps to put a list of integers in nondecreasing order. In rotation.py implement best(xs) using moves from inversions. Return the smallest number of left rotations of xs that minimizes moves, zero for empty. Never mutate the input. Only stdlib.""",
        "modules": {
            "inversions": ["from inversions import moves\nassert moves([3,1,2])==2"],
            "rotation": ["from rotation import best\nassert best([3,1,2])==1"],
        },
        "hidden": """from inversions import moves
from rotation import best
from itertools import product
def ref(x):
    return sum(a>b for i,a in enumerate(x) for b in x[i+1:])
for n in range(6):
    for x in product([-2,0,1],repeat=n):
        a=list(x)
        assert moves(a)==ref(x) and a==list(x)
        assert best(a)==min(range(max(1,n)),key=lambda i:ref(x[i:]+x[:i])) and a==list(x)""",
    },
    "sampling": {
        "task": """Implement two Python modules. In runs.py implement folded(xs) returning the list obtained by replacing each maximal run of equal consecutive integers with one copy. In deletion.py implement shortest(xs) using folded from runs. Return the minimum length after deleting exactly one element of the original list then applying folded. For empty input return zero. No mutation. Only stdlib.""",
        "modules": {
            "runs": ["from runs import folded\nassert folded([1,1,2,1])==[1,2,1]"],
            "deletion": ["from deletion import shortest\nassert shortest([1,2,1])==1"],
        },
        "hidden": """from runs import folded
from deletion import shortest
from itertools import groupby,product
def ref(x):
    return [k for k,g in groupby(x)]
for n in range(7):
    for x in product([-1,0,2],repeat=n):
        a=list(x)
        assert folded(a)==ref(x) and a==list(x)
        assert shortest(a)==min((len(ref(x[:i]+x[i+1:])) for i in range(n)),default=0)
        assert a==list(x)""",
    },
}
ORIGINAL = first.manifest


def manifest():
    s = ORIGINAL()
    for _, _, arm, cfg in s["jobs"]:
        cfg["swarm_panel_errors"] = 1
    s["scripts"]["extension"] = p.run.fingerprint(Path(__file__).read_text())
    s["protocol"] += (
        " Updated finish + radius one. Separate last two fresh projects. No historical pooling."
    )
    return s


async def run(action):
    if action == "historical":
        p.run.require_integrity()
        old = undo(p.run.source_hashes(), "uncertainty_graph/finish")
        with patch.object(p.run, "source_hashes", return_value=old):
            await first.main("report")
        return
    with (
        patch.object(first, "OUT", OUT),
        patch.object(first, "TASKS", {**first.TASKS, **NEW}),
        patch.object(first, "manifest", manifest),
    ):
        await first.main(action)


if __name__ == "__main__":
    with (
        patch.object(
            p,
            "TASKS",
            first.TASKS if sys.argv[1] == "historical" else {**first.TASKS, **NEW},
        ),
        patch.object(p, "OUT", first.OUT if sys.argv[1] == "historical" else OUT),
    ):
        asyncio.run(run(sys.argv[1]))
