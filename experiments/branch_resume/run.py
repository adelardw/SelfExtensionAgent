"""Fresh fault targets, same four arms and per-assignment limits."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.branch_trial import run as trial

r = trial.r
DATA = Path(__file__).resolve().parent / "trial"
CASES = {
    "scan": r.FunctionFault(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "    seq = iter(seq)\n    if initial == no_default:\n",
        "\n\ndef groupby(",
        (
            ("result = initial", "result = None"),
            ("binop(result, elem)", "binop(elem, result)"),
        ),
        "Fix accumulate to lazily return each running left fold. Emit the explicit initial value before consuming input. With no initial, seed from the first value if any.",
    ),
    "split": r.FunctionFault(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "    if pred is None:\n        pred = bool\n\n    t1, t2, p = tee(iterable, 3)\n",
        "\n\ndef powerset(",
        (("map(not_, p1)", "p1"), ("compress(t2, p2)", "compress(t2, map(not_, p2))")),
        "Repair partition to produce two independent lazy streams in false-then-true order, preserving input order and evaluating the predicate once per item. Default to bool for None.",
    ),
    "filename": r.FunctionFault(
        "django",
        "swe",
        "django/utils/text.py",
        "tests/utils_tests/test_text.py",
        '    s = str(name).strip().replace(" ", "_")\n',
        "\n\n@keep_lazy_text\ndef get_text_list(",
        ((r"[^-\w.]", r"[^\w.]"), ('{"", ".", ".."}', '{"", "."}')),
        "Repair get_valid_filename to preserve dashes, Unicode word characters and dots after whitespace normalization, removing other punctuation. Reject empty, current and parent directory names with SuspiciousFileOperation.",
    ),
    "product": r.FunctionFault(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "    for ((i, k1), x), ((k2, j), y) in itertools.product(A.items(), B.items()):\n",
        "\n\ndef outer(",
        (("if k1 != k2:", "if i != j:"), ("C.get((i, j), 0.0)", "C.get((j, i), 0.0)")),
        "Restore matmul2d for dictionaries of sparse matrix entries keyed by (row,column). Contract the common dimension, accumulate contributions, retain explicit zeros and omit untouched coordinates.",
    ),
    "match": r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/scores.py",
        "nltk/test/unit/test_metrics.py",
        '        same length.\n    """\n    if len(reference) != len(test):\n',
        "\n\ndef precision(",
        (
            ('raise ValueError("Lists must have the same length.")', "return 0.0"),
            ("sum(x == y", "sum(x != y"),
        ),
        "Restore accuracy to return the fraction of matching positions between two nonempty ordered lists, raising ValueError when lengths differ.",
    ),
    "categorical": r.FunctionFault(
        "keras",
        "ml",
        "keras/src/utils/numerical_utils.py",
        "keras/src/utils/numerical_utils_test.py",
        '    x = np.array(x, dtype="int64")\n',
        "\n\ndef encode_categorical_inputs(",
        (
            ("np.max(x) + 1", "np.max(x) + 2"),
            (
                "categorical[np.arange(batch_size), x] = 1",
                "categorical[np.arange(batch_size), x] = 0",
            ),
        ),
        "Repair to_categorical for NumPy inputs. Generate a one-hot matrix using the supplied class count or infer the minimal count, preserve batch dimensions and collapse a trailing singleton column. Keep tensor dispatch intact.",
    ),
    "perm": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Perm.lean",
        "List.Perm.length_eq",
        "theorem Perm.length_eq {l₁ l₂ : List α} (p : l₁ ~ l₂) : length l₁ = length l₂ := by\n",
        "\ntheorem Perm.contains_eq",
        (
            (
                "  induction p with\n  | nil => rfl\n  | cons _ _ ih => simp only [length_cons, ih]\n  | swap => rfl\n  | trans _ _ ih₁ ih₂ => simp only [ih₁, ih₂]\n",
                "  rfl\n",
            ),
        ),
        "Restore Perm.length_eq in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}


def setup():
    return {
        "toolz": ("accumulate", "no_default='__NO_DEFAULT__'\n"),
        "more": (
            "partition",
            "from itertools import tee,compress\nfrom operator import not_\n",
        ),
        "django": (
            "get_valid_filename",
            "import re\nclass SuspiciousFileOperation(Exception): pass\n",
        ),
        "river": ("matmul2d", "import itertools\n"),
        "nltk": ("accuracy", ""),
        "keras": (
            "to_categorical",
            "import numpy as np\nfrom types import SimpleNamespace\nbackend=SimpleNamespace(is_tensor=lambda x:False)\n",
        ),
    }


PUBLIC = {
    "toolz": {
        "initial": "assert list(accumulate(max,[],5))==[5]",
        "order": "assert list(accumulate(lambda a,b:a-b,[3,2,1]))==[3,1,0]",
        "empty": "assert list(accumulate(min,[]))==[]",
        "sum": "assert list(accumulate(lambda x,y:x+y,[1,3]))==[1,4]",
    },
    "more": {
        "false": "assert list(partition(None,[0,1,0])[0])==[0,0]",
        "true": "assert list(partition(lambda x:x<3,[4,1,2])[1])==[1,2]",
        "empty": "assert list(map(list,partition(bool,[])))==[[],[]]",
        "stream": "assert next(partition(bool,[0,2])[1])==2",
    },
    "django": {
        "dashes": "assert get_valid_filename('a-b.txt')=='a-b.txt'",
        "parent": "try: get_valid_filename('..')\nexcept SuspiciousFileOperation:pass\nelse:raise AssertionError",
        "spaces": "assert get_valid_filename(' x y ')=='x_y'",
        "punct": "assert get_valid_filename('abc!*')=='abc'",
    },
    "river": {
        "offdiag": "assert matmul2d({(0,2):2},{(2,1):3})=={(0,1):6}",
        "sum": "assert matmul2d({(0,1):2,(0,2):4},{(1,2):3,(2,2):1})=={(0,2):10}",
        "empty": "assert matmul2d({},{(0,1):2})=={}",
        "zero": "assert matmul2d({(0,2):0},{(2,0):3})=={(0,0):0}",
    },
    "nltk": {
        "identity": "assert accuracy([2],[2])==1",
        "length": "try: accuracy([0],[1,2])\nexcept ValueError: pass\nelse:raise AssertionError",
        "half": "assert accuracy([1,0],[1,1])==.5",
        "mismatch": "assert accuracy([1],[0])==0",
    },
    "keras": {
        "infer": "assert to_categorical([2,0]).shape==(2,3)",
        "values": "assert to_categorical([1],2).tolist()==[[0,1]]",
        "column": "assert to_categorical([[1],[0]],3).shape==(2,3)",
        "batch": "assert to_categorical([[0,1],[1,1]],2).shape==(2,2,2)",
    },
}
HIDDEN = {
    "toolz": """from operator import sub
from itertools import islice, count
for s in ([],[2],[4,2,1,5]):
 for a in ((),(0,),(5,)):
  assert list(accumulate(sub,iter(s),*a))==list(reference(sub,s,*a))
assert list(islice(accumulate(sub,count()),4))==[0,-1,-3,-6]""",
    "more": """from itertools import product
for s in product(range(3),repeat=4):
 seen=[]
 a,b=partition(lambda x:seen.append(x) or x%2,iter(s))
 assert not seen
 assert list(b)==[x for x in s if x%2]
 assert list(a)==[x for x in s if not x%2] and seen==list(s)""",
    "django": """for s in ['','.','..','*/','-','x - é','東京-таб','..!?',' ../x','a/b. _',' abc ']:
 try: expected=reference(s)
 except SuspiciousFileOperation:
  try:get_valid_filename(s)
  except SuspiciousFileOperation:continue
  raise AssertionError
 assert get_valid_filename(s)==expected""",
    "river": """for A in [{(0,2):-1,(0,3):1},{('x','y'):2},{(i,k):i-k for i in range(3) for k in range(5)}]:
 for B in [{(2,3):1,(3,3):1},{('y','z'):4},{(k,j):k+j for j in range(4) for k in range(5)}]:
  assert matmul2d(A,B)==reference(A,B)""",
    "nltk": """from itertools import product
for a in product('ab',repeat=5):
 for b in product('ab',repeat=5):
  assert accuracy(list(a),list(b))==reference(a,b)
try:accuracy([1,2],[])
except ValueError:pass
else:raise AssertionError""",
    "keras": """for x in [np.array([3,0,1]),np.array([[2],[0]]),np.array([[1,2],[0,2]]),np.array([[[0],[2]],[[1],[0]]])]:
 for n in (None,5):
  assert np.array_equal(to_categorical(x,n),reference(x,n))
import ast,inspect
def dispatch(f):
 return ast.dump(ast.parse(inspect.getsource(f)).body[0].body[1])
assert dispatch(to_categorical)==dispatch(reference)""",
}


# A source-level guard for the untouched tensor branch, outside model control.
def manifest():
    m = trial_manifest()
    m["scripts"]["branch_resume/run.py"] = r.field.core.fingerprint(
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
                sys.executable, "-m", "experiments.branch_resume.run", str(i), "--live"
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(6)))):
            raise RuntimeError("incomplete trial")
    else:
        with inputs():
            await trial.main()


if __name__ == "__main__":
    asyncio.run(main())
