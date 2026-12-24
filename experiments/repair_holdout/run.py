"""Three fresh targets, fixed pilot releases and budget."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.repair_compact import run as pilot

d = pilot.d
DATA = Path(__file__).resolve().parent / "trial"
CASES = {
    "chunks": d.r.FunctionFault(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "    it = zip_longest(*args, fillvalue=no_pad)\n",
        "\n\ndef count(",
        (
            ("len(seq) % n", "len(seq) % n + 1"),
            ("yield prev[:lo]", "yield prev[:lo + 1]"),
        ),
        "Fix partition_all to emit tuples of at most n elements lazily for positive sizes. Preserve the final incomplete tuple for both sized collections and single-pass iterators, never leak padding, and avoid element equality tests.",
    ),
    "windows": d.r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/segmentation.py",
        "nltk/test/unit/test_metrics.py",
        "    wd = 0\n",
        "\n\n# Generalized Hamming Distance",
        (
            ("range(len(seg1) - k + 1)", "range(len(seg1) - k)"),
            ("wd += ndiff", "wd += min(1, ndiff)"),
        ),
        "Repair windowdiff to average over all overlapping text segmentation windows. Use absolute boundary count discrepancies when weighted, otherwise one penalty per mismatched window. Retain validation and custom boundary markers.",
    ),
    "membership": d.r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/OfFn.lean",
        "List.ofFn_eq_nil_iff",
        "theorem ofFn_eq_nil_iff {f : Fin n → α} : ofFn f = [] ↔ n = 0 := by\n",
        "\n@[simp]\ntheorem ofFn_getElem",
        (
            (
                "  cases n <;> simp only [ofFn_zero, ofFn_succ, Nat.succ_ne_zero, reduceCtorEq]\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of ofFn_eq_nil_iff in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}
SETUP = {
    "toolz": ("partition_all", "from itertools import zip_longest\nno_pad=object()\n"),
    "nltk": ("windowdiff", ""),
}
PUBLIC = {
    "toolz": """assert list(partition_all(2,[1,2,3]))==[(1,2),(3,)]
assert list(partition_all(2,iter([1,2])))==[(1,2)]
""",
    "nltk": """assert windowdiff('0001','0000',2)==1/3
assert windowdiff('110','000',3,weighted=True)==2
""",
}
HIDDEN = {
    "toolz": """for n in range(1,10):
 for k in range(50):
  rows=[None if j%3==0 else j for j in range(k)]
  expected=[tuple(rows[i:i+n]) for i in range(0,k,n)]
  assert list(partition_all(n,rows))==expected
  assert list(partition_all(n,iter(rows)))==expected
from itertools import islice, count
assert list(islice(partition_all(2,count()),2))==[(0,1),(2,3)]
""",
    "nltk": """import itertools
for k in range(1,6):
 for w in (True,False):
  for a in itertools.product((0,1),repeat=5):
   for b in itertools.product((0,1),repeat=5):
    assert windowdiff(a,b,k,0,w)==reference(a,b,k,0,w)
for args in [('0','11',1),('0','1',2)]:
 try:windowdiff(*args)
 except ValueError:pass
 else:raise AssertionError
""",
}


def manifest():
    m = pilot.manifest()
    m["scripts"]["repair_holdout/run.py"] = d.r.field.core.fingerprint(
        Path(__file__).read_text()
    )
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
        settings=pilot.settings,
        releases=pilot.releases,
    ):
        yield


async def main():
    if sys.argv[1:] == ["live", "--live"]:

        async def shard(i):
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.repair_holdout.run", str(i), "--live"
            )
            return await process.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(4)))):
            raise RuntimeError("incomplete trial")
    else:
        with inputs():
            await d.main()


if __name__ == "__main__":
    asyncio.run(main())
