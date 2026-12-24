"""Fresh targets on three previously seen releases. Reuse the frozen trial driver."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.diverse_swarm import run as d

DATA = Path(__file__).resolve().parent / "trial"
CASES = {
    "unique": d.r.FunctionFault(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "    seenset = set()\n    seenset_add = seenset.add\n",
        "\n\ndef unique_justseen(",
        (
            ("if k not in seenset:", "if k in seenset:"),
            ("if k not in seenlist:", "if k in seenlist:"),
        ),
        "Fix unique_everseen so it lazily emits the first original item for each distinct key in order, even with unhashable keys or missing key function.",
    ),
    "vector": d.r.FunctionFault(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "    C = {}\n\n    for (i, xi), ((j, k), ai) in itertools.product(x.items(), A.items()):\n",
        "\n\ndef matmul2d(",
        (("if i != j:", "if i != k:"), ("C.get(k, 0.0) + xi * ai", "xi * ai")),
        "Restore dotvecmat for sparse feature projections. Multiply a dictionary row vector by a sparse (row,column) dictionary matrix. Accumulate all contributions by output column, omitting columns with no matching row.",
    ),
    "reverse": d.r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_reverse",
        "theorem countP_reverse {l : List α} : countP p l.reverse = countP p l := by\n",
        "\ntheorem countP_mono_left",
        (("  simp [countP_eq_length_filter, filter_reverse]\n", "  rfl\n"),),
        "Restore the proof of countP_reverse in Lean's original prelude using existing imports only. No admissions or statement changes.",
    ),
}
SETUP = {"more": ("unique_everseen", ""), "river": ("dotvecmat", "import itertools\n")}
PUBLIC = {
    "more": """assert list(unique_everseen('ABBA'))==['A','B']
assert list(unique_everseen([[1],[1],[2]]))==[[1],[2]]
""",
    "river": """assert dotvecmat({0:1,1:3},{(0,1):4,(1,1):2,(1,3):1})=={1:10,3:3}
""",
}
HIDDEN = {
    "more": """from itertools import product, islice, cycle
for n in range(6):
 for xs in product(range(3), repeat=n):
  for key in [None,lambda x: x%2,lambda x:[x%2],lambda x:{x},lambda x: x if x%2 else [x]]:
   assert list(unique_everseen(iter(xs),key))==list(reference(iter(xs),key))
assert list(islice(unique_everseen(cycle([1,1,2,3])),3))==[1,2,3]
""",
    "river": """for mask in range(32):
 for rows in range(8):
  x={str(i):i-1 for i in range(3) if rows & (1<<i)}
  A={(str(j%3),j%2):j-2 for j in range(5) if mask & (1<<j)}
  assert dotvecmat(x.copy(),A.copy())==reference(x,A)
""",
}

original = d.manifest


def manifest():
    m = original()
    m["scripts"]["diverse_followup/run.py"] = d.r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = m["criterion"].replace("Five releases", "Three reused releases")
    return m


@contextmanager
def inputs():
    with patch.multiple(
        d,
        DATA=DATA,
        CASES=CASES,
        SETUP=SETUP,
        PUBLIC=PUBLIC,
        HIDDEN=HIDDEN,
        manifest=manifest,
    ):
        yield


async def main():
    if sys.argv[1:] == ["live", "--live"]:

        async def shard(i):
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.diverse_followup.run",
                str(i),
                "--live",
            )
            return await process.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(4)))):
            raise RuntimeError("incomplete trial")
    else:
        with inputs():
            await d.main()


if __name__ == "__main__":
    asyncio.run(main())
