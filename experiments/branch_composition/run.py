"""Third, fixed series on separate functions, with the nested merge enabled."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.branch_trial import run as trial

r = trial.r
DATA = Path(__file__).resolve().parent / "trial"
CASES = {
    "ranges": r.FunctionFault(
        "boltons",
        "swe",
        "boltons/strutils.py",
        "tests/test_strutils.py",
        "    for x in range_string.strip().split(delim):\n",
        "\n\ndef format_int_list(",
        (
            ("max(range_limits)+1", "max(range_limits)"),
            ("return sorted(output)", "return output"),
        ),
        "Repair parse_int_list for nonnegative integers. Return sorted values with multiplicity, inclusive ranges in either direction, custom delimiters, and skip empty entries.",
    ),
    "cycle": r.FunctionFault(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "    iters = itertools.cycle(map(iter, seqs))\n",
        "\n\ndef unique(",
        (
            ("yield next(itr)", "yield next(itr) or None"),
            (
                "predicate = partial(operator.is_not, itr)",
                "predicate = lambda x: False",
            ),
        ),
        "Fix interleave so it visits each stream in turn, skips exhausted streams and continues with surviving ones. Do not lose None values. Be lazy and handle infinite inputs.",
    ),
    "poly": r.FunctionFault(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "    n = len(coefficients)\n    if n == 0:\n",
        "\n\ndef sum_of_squares(",
        (("type(x)(0)", "type(x)(1)"), ("reversed(range(n))", "range(n)")),
        "Repair polynomial_eval for descending degree coefficients including empty input yielding typed zero. Preserve support for Decimal, Fraction, complex and integers.",
    ),
    "features": r.FunctionFault(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "    if len(x) < len(y):\n",
        "\n\ndef chain_dot(",
        (("xi * y[i]", "xi + y[i]"), ("x[i] * yi", "x[i] - yi")),
        "Restore dot for sparse dictionary features. Sum products over shared keys and use the smaller dictionary to iterate. Missing keys contribute zero.",
    ),
    "labels": r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "    len_label2 = len(label2)\n",
        "\n\ndef interval_distance(",
        (
            ("m = 0.67", "m = 0.33 + 0.01"),
            ("elif len_intersection > 0:", "elif len_intersection < 0:"),
        ),
        "Restore masi_distance for sets with nonempty union as one minus Jaccard similarity times agreement. Weight equal sets 1, strict containment 0.67, other overlaps 0.33 and disjoint sets 0.",
    ),
    "membership": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Perm.lean",
        "List.Perm.mem_iff",
        "theorem Perm.mem_iff {a : α} {l₁ l₂ : List α} (p : l₁ ~ l₂) : a ∈ l₁ ↔ a ∈ l₂ := by\n",
        "\ngrind_pattern Perm.mem_iff",
        (
            (
                "  induction p with\n  | nil => rfl\n  | cons _ _ ih => simp only [mem_cons, ih]\n  | swap => simp only [mem_cons, or_left_comm]\n  | trans _ _ ih₁ ih₂ => simp only [ih₁, ih₂]\n",
                "  rfl\n",
            ),
        ),
        "Restore Perm.mem_iff in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}
CASES["matrix"] = r.FunctionFault(
    "sklearn",
    "ml",
    "sklearn/metrics/cluster/_bicluster.py",
    "sklearn/metrics/cluster/tests/test_bicluster.py",
    "    a_rows, a_cols, b_rows, b_cols = _check_rows_and_columns(a, b)\n    n_a = a_rows.shape[0]\n    n_b = b_rows.shape[0]\n    result = np.array(\n",
    "\n\n@validate_params(",
    (("a_cols[i]", "a_cols[0]"), ("b_rows[j]", "b_rows[0]")),
    "Restore _pairwise_similarity for biclustering. Apply the supplied similarity to every ordered pair of biclusters, keeping row and column masks of each cluster together. Return the full rectangular NumPy matrix.",
)


def setup():
    return {
        "toolz": (
            "interleave",
            "import itertools,operator\nfrom functools import partial\n",
        ),
        "more": (
            "polynomial_eval",
            "from itertools import repeat\nfrom math import sumprod as _sumprod\n",
        ),
        "boltons": ("parse_int_list", ""),
        "river": ("dot", ""),
        "nltk": ("masi_distance", ""),
        "sklearn": (
            "_pairwise_similarity",
            "import numpy as np\ndef _check_rows_and_columns(a,b):return (*a,*b)\ndef evaluate(n,m):return _pairwise_similarity((np.arange(n)+1,np.arange(n)+2),(np.arange(m)+3,np.arange(m)+4),lambda x,y,z,t:x*1000+y*100+z*10+t)\n",
        ),
    }


PUBLIC = {
    "toolz": {
        "survivor": "assert list(interleave(['a','bc']))==list('abc')",
        "empty": "assert list(interleave([]))==[]",
        "zero": "assert list(interleave([[0],[2]]))==[0,2]",
        "mixed": "assert list(interleave([[],[None,0]]))==[None,0]",
    },
    "more": {
        "empty": "assert polynomial_eval([],3)==0",
        "constant": "assert polynomial_eval([7],2)==7",
        "direction": "assert polynomial_eval([2,4],3)==10",
        "zero": "assert polynomial_eval([1,2,4],0)==4",
    },
    "boltons": {
        "sort": "assert parse_int_list('3,1')==[1,3]",
        "end": "assert parse_int_list('1-2')==[1,2]",
        "reverse": "assert parse_int_list('4-2')==[2,3,4]",
        "empty": "assert parse_int_list('')==[]",
    },
    "river": {
        "small": "assert dot({'a':2},{'a':3,'b':4})==6",
        "large": "assert dot({1:2,2:3},{2:4})==12",
        "empty": "assert dot({},{})==0",
        "orthogonal": "assert dot({'a':1},{'b':1})==0",
    },
    "nltk": {
        "equal": "assert masi_distance({1},{1})==0",
        "subset": "assert abs(masi_distance({2},{1,2})-.665)<1e-8",
        "overlap": "assert abs(masi_distance({1,2},{2,3})-.89)<1e-8",
        "disjoint": "assert masi_distance({1},{2})==1",
    },
    "sklearn": {
        "rows": "assert evaluate(2,1).tolist()==[[1234],[2334]]",
        "cols": "assert evaluate(1,2).tolist()==[[1234,1245]]",
        "shape": "assert evaluate(2,3).shape==(2,3)",
        "single": "assert evaluate(1,1).item()==1234",
    },
}
HIDDEN = {
    "toolz": """from itertools import count,islice
for streams in [[],[[],[],[1]],[[2,0,None],[False,4],[1,2,3,7]],['abc','de','f']]:
 assert list(interleave(map(iter,streams)))==list(reference(streams))
assert list(islice(interleave([count(),[-1]]),6))==[0,-1,1,2,3,4]""",
    "more": """from decimal import Decimal
from fractions import Fraction
for x in [Decimal('1.5'),Fraction(1,3),0,1j,3,-4]:
 for a in [[],[1,0,1],[9,0,3,-8,2]]:
  assert polynomial_eval(a,x)==reference(a,x)
 assert type(polynomial_eval([],x)) is type(x)""",
    "boltons": """for s in ('3-1,4,0,,8','1-1',' 4,3,4,7-9','1,2,,3','9-5,6-4'):
 assert parse_int_list(s.replace(',','|').replace('-','~'),'|','~')==reference(s)
try:parse_int_list('a,3')
except ValueError:pass
else:raise AssertionError""",
    "river": """for a in [{}, {'a':-1},{1:3,2:5},{0:4,1:7,2:2}]:
 for b in [{1:0,2:3,'a':-2},{1:7},{'a':4},{0:6,2:-2}]:
  assert dot(a,b)==dot(b,a)==reference(a,b)""",
    "nltk": """from itertools import combinations
s=[set(z) for i in range(5) for z in combinations(range(4),i)]
for a in s:
 for b in s:
  if a or b: assert abs(masi_distance(a,b)-reference(a,b))<1e-12""",
    "sklearn": """for n,m in [(3,5),(5,3),(7,7)]:
 a=np.arange(n*4).reshape(n,4)
 b=np.arange(m*4).reshape(m,4)
 args=((a,-a),(b,-b),lambda r,s,t,u:float(r@u+3*s@t))
 assert np.array_equal(_pairwise_similarity(*args),reference(*args))""",
}


def manifest():
    m = trial_manifest()
    m["scripts"]["branch_composition/run.py"] = r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    return m


trial_manifest = trial.manifest


@contextmanager
def inputs():
    with patch.multiple(
        trial,
        DATA=DATA,
        CASES=CASES,
        PUBLIC=PUBLIC,
        HIDDEN=HIDDEN,
        setup=setup,
        manifest=manifest,
    ):
        yield


async def main():
    if sys.argv[1:] == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "experiments.branch_composition.run",
                str(i),
                "--live",
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(6)))):
            raise RuntimeError("incomplete trial")
    else:
        with inputs():
            await trial.main()


if __name__ == "__main__":
    asyncio.run(main())
