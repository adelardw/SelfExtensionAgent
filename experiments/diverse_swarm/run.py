"""Frozen field pilot. The only task solver is the production CodingHarness."""

import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.joint_swarm import run as r

from . import releases

DATA = Path(__file__).resolve().parent / "trial"
ARMS = ("solo", "previous", "recursive")
MODELS = r.MODELS
CASES = {
    "rank": r.FunctionFault(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "    pool = tuple(iterable)\n    n = len(pool)\n    if (r < 0) or (r > n):\n        raise ValueError\n",
        "\n\ndef prepend(",
        (("index += c", "index += c - 1"), ("while index >= c:", "while index > c:")),
        "Repair nth_combination so positive and negative indexing match lexicographic combinations including block boundaries, empty and invalid inputs. Preserve direct indexing without materializing earlier combinations.",
    ),
    "table": r.FunctionFault(
        "mlxtend",
        "ml",
        "mlxtend/evaluate/mcnemar.py",
        "mlxtend/evaluate/tests/test_mcnemar_table.py",
        "    m1_vs_true = (y_target == y_model1).astype(int)\n",
        "\n\ndef mcnemar_tables",
        (
            ("m1_vs_true - m2_vs_true", "m2_vs_true - m1_vs_true"),
            ("plus_true == 0", "plus_true <= 1"),
        ),
        "Restore mcnemar_table for paired classifiers. Rows distinguish first classifier correct then wrong, columns do the same for the second. Preserve validation and integer counts.",
    ),
    "erase": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Erase.lean",
        "List.eraseP_sublist",
        "theorem eraseP_sublist {l : List α} : l.eraseP p <+ l := by\n",
        "\ngrind_pattern eraseP_sublist",
        (
            (
                "  match exists_or_eq_self_of_eraseP p l with\n  | .inl h => rw [h]; apply Sublist.refl\n  | .inr ⟨c, l₁, l₂, _, _, h₃, h₄⟩ => rw [h₄, h₃]; simp\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of eraseP_sublist in the original Lean prelude. Keep the theorem statement and imports fixed. Use ordinary tactics without admissions.",
    ),
    "ranges": r.FunctionFault(
        "boltons",
        "swe",
        "boltons/iterutils.py",
        "tests/test_iterutils.py",
        "    input_stop = input_offset + input_size\n",
        "\n\ndef pairwise(",
        (
            ("input_offset % (chunk_size - overlap_size)", "input_offset % chunk_size"),
            (
                "range(input_offset, input_stop, chunk_size - overlap_size)",
                "range(input_offset, input_stop, chunk_size)",
            ),
        ),
        "Fix chunk_ranges for overlapping chunks and aligned nonzero offsets. Preserve half-open bounds and stop after the final covering chunk. Keep validation.",
    ),
    "normalize": r.FunctionFault(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "    if not y_pred:\n        return y_pred\n",
        "\n\ndef prod(",
        (
            ("max(y_pred.values())", "min(y_pred.values())"),
            ("total = 0.0", "total = 1.0"),
        ),
        "Fix softmax for arbitrary finite scores including large differences and translations. Normalize the mapping in place and preserve empty inputs.",
    ),
    "monotone": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_mono_left",
        "theorem countP_mono_left (h : ∀ x ∈ l, p x → q x) : countP p l ≤ countP q l := by\n",
        "\ntheorem countP_congr",
        (
            (
                "  induction l with\n  | nil => apply Nat.le_refl\n  | cons a l ihl =>\n    rw [forall_mem_cons] at h\n    have ⟨ha, hl⟩ := h\n    simp [countP_cons]\n    cases h : p a\n    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]\n      apply Nat.le_trans ?_ (Nat.le_add_right _ _)\n      apply ihl hl\n    · simp only [↓reduceIte, ha h, succ_le_succ_iff]\n      apply ihl hl\n",
                "  rfl\n",
            ),
        ),
        "Repair the proof of countP_mono_left in Lean's original prelude using existing imports only. No admissions or statement changes.",
    ),
}
SETUP = {
    "more": (
        "nth_combination",
        "from itertools import combinations\nfrom math import comb\n",
    ),
    "mlxtend": ("mcnemar_table", "import numpy as np\n"),
    "river": ("softmax", "import math\nimport numpy as np\n"),
    "boltons": (
        "chunk_ranges",
        """def _validate_positive_int(value,name,strictly_positive=True):
 value=int(value)
 if value<0 or (strictly_positive and value==0): raise ValueError('expected a positive integer '+name)
 return value
""",
    ),
}
PUBLIC = {
    "more": """assert nth_combination(range(5),3,-1)==(2,3,4)
assert nth_combination(range(4),2,3)==(1,2)
""",
    "boltons": """assert list(chunk_ranges(10,5,10,1))==[(10,15),(14,19),(18,20)]
""",
    "mlxtend": """y=np.array([1,0,1,1])
np.testing.assert_array_equal(mcnemar_table(y,y,1-y),[[0,4],[0,0]])
""",
    "river": """p={'a':1.,'b':1.}
assert softmax(p)=={'a':0.5,'b':0.5}
""",
}
HIDDEN = {
    "more": """for n in range(8):
 for k in range(n+1):
  data=[i//2 for i in range(n)]
  seq=list(combinations(data,k))
  for i in range(-len(seq),len(seq)):
   assert nth_combination(iter(data),k,i)==seq[i]
  for i in (-len(seq)-1,len(seq)):
   try:nth_combination(data,k,i)
   except IndexError:pass
   else:raise AssertionError
for k in [-1,5]:
 try:nth_combination(range(4),k,0)
 except ValueError:pass
 else:raise AssertionError
assert nth_combination(range(35),12,-2)==reference(range(35),12,-2)
""",
    "boltons": """import itertools
for args in itertools.product(range(1,14),range(1,8),range(9),range(7),[True,False]):
 if args[3]<args[1]:
  assert list(chunk_ranges(*args))==list(reference(*args))
for args in [(-1,2),(4,0),(2,2,-1),(8,2,1,-1)]:
 try:list(chunk_ranges(*args))
 except ValueError:pass
 else:raise AssertionError
""",
    "mlxtend": """import itertools
for states in itertools.product(range(4),repeat=4):
 target=np.array([7,3,3,7])
 a=np.where(np.array(states)//2,9,target)
 b=np.where(np.array(states)%2,9,target)
 actual=mcnemar_table(target,a,b)
 assert np.asarray(actual).dtype.kind in "iu"
 np.testing.assert_array_equal(actual,np.bincount(states,minlength=4).reshape(2,2))
for bad in (a[:-1],a[:,None]):
 for args in [(bad,a,b),(b,bad,a),(a,b,bad)]:
  try:mcnemar_table(*args)
  except ValueError:pass
  else:raise AssertionError
""",
    "river": """for x in [[],[1.],[-999.,-995.,0.],[1,2,3],[7,7,7],[1e5,-1e5,0]]:
 for offset in (-2000,0,2000):
  d={str(i):float(z+offset) for i,z in enumerate(x)}
  expected=reference(d.copy())
  assert softmax(d) is d and set(d)==set(expected)
  for k in d: assert math.isclose(d[k],expected[k],abs_tol=1e-14,rel_tol=1e-12)
""",
}


baseline = r.settings


def settings(arm, model):
    return {
        **baseline("solo" if arm == "solo" else "recursive", model),
        "check_receipt": True,
        "swarm_diversity": arm == "recursive",
    }


def study():
    stack = ExitStack()
    for key, value in {
        "ROOT": DATA,
        "ARMS": ARMS,
        "CASES": CASES,
        "SETUP": SETUP,
        "PUBLIC": PUBLIC,
        "HIDDEN": HIDDEN,
        "settings": settings,
    }.items():
        stack.enter_context(patch.object(r, key, value))
    stack.enter_context(patch.dict(r.sources.SOURCES, releases.RELEASES))
    stack.enter_context(r.study())
    return stack


def manifest():
    m = r.manifest()
    for filename in (
        Path(__file__),
        Path(releases.__file__),
        Path(r.field.core.__file__),
    ):
        m["scripts"][str(filename.relative_to(DATA.parents[1]))] = (
            r.field.core.fingerprint(filename.read_text())
        )
    m["criterion"] = (
        "Exploratory. Verified final delivery vs previous and solo, grouped by source release. Require positive by domain and model against both and two-sided sign p<.025 per comparison. Five releases cannot pass this criterion. No exclusions, substitutions or repeat assignments."
    )
    return m


async def main():
    args = sys.argv[1:]
    with study():
        freeze = r.field.core.freeze
        path = DATA / "manifest.json"
        if args == ["prepare"]:
            DATA.mkdir(exist_ok=True)
            for repo in sorted({c.repo for c in CASES.values()}):
                print(repo, r.sources.prepare(repo))
            await r.repair.controls()
            freeze(path, manifest())
            return
        if not path.exists():
            raise ValueError("prepare first")
        freeze(path, manifest())
        if args == ["score"]:
            return await r.repair.score()
        if args == ["live", "--live"]:

            async def shard(i):
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.diverse_swarm.run",
                    str(i),
                    "--live",
                )
                return await process.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(4)))):
                raise RuntimeError("incomplete trial")
        elif len(args) == 2 and args[0] in ("0", "1", "2", "3") and args[1] == "--live":
            for job in [j for i in range(len(CASES)) for j in r.base.jobs(i)][
                int(args[0]) :: 4
            ]:
                await r.repair.live(*job)
        else:
            raise ValueError("prepare, score, or live --live")


if __name__ == "__main__":
    asyncio.run(main())
