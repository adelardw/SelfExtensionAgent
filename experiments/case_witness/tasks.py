"""Held-out functions relative to the 21-target hypothesis allocation study."""

import ast
from dataclasses import dataclass

from experiments.branch_trial.run import r


@dataclass(frozen=True)
class Body(r.Fault):
    def parts(self):
        text = (r.sources.tree(self.repo) / self.target).read_text()
        (fn,) = [
            x
            for x in ast.parse(text).body
            if isinstance(x, ast.FunctionDef) and x.name == self.before
        ]
        lines = text.splitlines(keepends=True)
        a = fn.body[int(ast.get_docstring(fn) is not None)].lineno - 1
        b = fn.end_lineno
        original = "".join(lines[a:b])
        broken = original
        for old, new in self.mutation:
            if broken.count(old) != 1:
                raise ValueError((self.repo, old))
            broken = broken.replace(old, new)
        return "".join(lines[:a]), original, broken, "".join(lines[b:])


CASES = {
    "lookup": Body(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "get",
        "",
        (
            ("return seq[ind[0]],", "return seq[ind[0]]"),
            (
                "tuple(_get(i, seq, default) for i in ind)",
                "tuple(_get(i, seq, default) for i in reversed(ind))",
            ),
        ),
        "Repair get. Preserve scalar access. List indices produce a tuple in input order including singletons, empties and duplicates. Apply the optional default per missing item.",
    ),
    "group": Body(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "grouper",
        "",
        (
            ("fillvalue=fillvalue", "fillvalue=None"),
            ("return zip(*iterators)", "return zip_longest(*iterators)"),
        ),
        "Repair grouper. Partition a single-pass source into non-overlapping tuples of size n. Preserve fill with custom padding, ignore dropping only the incomplete tail, and strict length validation.",
    ),
    "ranges": Body(
        "boltons",
        "swe",
        "boltons/strutils.py",
        "tests/test_strutils.py",
        "format_int_list",
        "",
        (("sorted(int_list)", "int_list"), ("if delim_space:", "if not delim_space:")),
        "Repair format_int_list to compress sorted distinct integers into maximal inclusive runs. Handle unordered input, singleton and duplicate values, custom separators and optional space after delimiters.",
    ),
    "words": Body(
        "django",
        "swe",
        "django/utils/text.py",
        "tests/utils_tests/test_text.py",
        "get_text_list",
        "",
        (("list_[:-1]", "list_[1:]"), ("str(list_[-1])", "str(list_[0])")),
        "Repair get_text_list for arbitrary items. Join all but the last with the localized comma and space, then a space, last_word and the last item. Preserve empty and singleton cases and localization.",
    ),
    "norm": Body(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "minkowski_distance",
        "",
        (("{*a.keys(), *b.keys()}", "a.keys()"), ("** (1 / p)", "** (1 / 2)")),
        "Repair minkowski_distance on sparse feature maps for all positive integer p. Missing features are zero. Return the p-norm of the difference.",
    ),
    "matrix": Body(
        "mlxtend",
        "ml",
        "mlxtend/evaluate/confusion_matrix.py",
        "mlxtend/evaluate/tests/test_confusion_matrix.py",
        "confusion_matrix",
        "",
        (
            ("pred_tmp != positive_label", "pred_tmp != 1"),
            ("zip(targ_tmp, pred_tmp)", "zip(pred_tmp, targ_tmp)"),
        ),
        "Restore confusion_matrix for multiclass and binary evaluation. True labels index rows, predicted labels columns. Preserve sorted union, single-class expansion, custom positive label and input length validation.",
    ),
    "mode": Body(
        "sklearn",
        "ml",
        "sklearn/utils/extmath.py",
        "sklearn/utils/tests/test_extmath.py",
        "weighted_mode",
        "",
        (
            ("counts > oldcounts", "counts >= oldcounts"),
            ("np.maximum(counts, oldcounts)", "counts + oldcounts"),
        ),
        "Fix weighted_mode for nonempty numeric arrays with positive weights. Return the smallest mode on ties and its total weight, keeping the reduced axis. Support flattened mode and scalar weight broadcasting.",
    ),
    "distance": Body(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "jaccard_distance",
        "",
        (
            ("len(label1.intersection(label2))", "len(label1.difference(label2))"),
            ("len(\n        label1.union(label2)", "len(\n        label1"),
        ),
        "Repair jaccard_distance for sets with nonempty union. Return the fraction of the union outside the intersection.",
    ),
    "cancel": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/BasicAux.lean",
        "List.append_cancel_right",
        "theorem append_cancel_right {as bs cs : List α} (h : as ++ bs = cs ++ bs) : as = cs := by\n",
        "\n@[simp] theorem append_cancel_left_eq",
        (
            (
                "  match as, cs with\n  | [], []       => rfl\n  | [], c::cs    => have aux := congrArg length h; simp +arith at aux\n  | a::as, []    => have aux := congrArg length h; simp +arith at aux\n  | a::as, c::cs => injection h with h₁ h₂; subst h₁; rw [append_cancel_right h₂]\n",
                "  rfl\n",
            ),
        ),
        "Restore append_cancel_right in its original Lean prelude. Preserve statement and imports, without admissions.",
    ),
}
SETUP = {
    "toolz": "import operator\nno_default=object()\ndef _get(i,s,d):\n try:return s[i]\n except (KeyError,IndexError):return d\n",
    "more": "from itertools import zip_longest\ndef _zip_equal(*xs):return zip(*xs,strict=True)\n",
    "boltons": "import collections\n",
    "django": "_=gettext_lazy=lambda s:s\n",
    "river": "",
    "mlxtend": "import numpy as np\nfrom itertools import product\n",
    "sklearn": "import numpy as np\n",
    "nltk": "",
}
PUBLIC = {
    "toolz": [
        "assert get(0,[4])==4",
        "assert get([],[])==()",
        "assert get([1],[7,2])==(2,)",
        "assert get([1,0,9],[7,2],-1)==(2,7,-1)",
    ],
    "more": [
        "assert list(grouper('ab',2))==[('a','b')]",
        "assert list(grouper([],3))==[]",
        "assert list(grouper('abc',2,'fill','x'))[-1]==('c','x')",
        "assert list(grouper('abc',2,'ignore'))==[('a','b')]",
    ],
    "boltons": [
        "assert format_int_list([])==''",
        "assert format_int_list([2,3])=='2-3'",
        "assert format_int_list([4,1,3])=='1,3-4'",
        "assert format_int_list([1,3],delim_space=True)=='1, 3'",
    ],
    "django": [
        "assert get_text_list([])==''",
        "assert get_text_list([7])=='7'",
        "assert get_text_list(['a','b'])=='a or b'",
        "assert get_text_list([1,2,3],'and')=='1, 2 and 3'",
    ],
    "river": [
        "assert minkowski_distance({},{},2)==0",
        "assert minkowski_distance({1:5},{1:1},2)==4",
        "assert minkowski_distance({1:3},{2:4},2)==5",
        "assert minkowski_distance({1:3},{1:1},1)==2",
    ],
    "mlxtend": [
        "assert confusion_matrix([0,1],[0,1]).trace()==2",
        "assert confusion_matrix([2],[2]).shape==(2,2)",
        "assert confusion_matrix([0,0],[1,1])[0,1]==2",
        "assert confusion_matrix([2,2],[2,2],True,2)[1,1]==2",
    ],
    "sklearn": [
        "assert weighted_mode([1,1],[1,2])[1].item()==3",
        "assert weighted_mode([1,1],[1,1])[0].item()==1",
        "assert weighted_mode([1,2],[2,2])[0].item()==1",
        "assert weighted_mode([2,3],[2,5])[1].item()==5",
    ],
    "nltk": [
        "assert jaccard_distance({1},{1})==0",
        "assert jaccard_distance({1},{2})==1",
        "assert jaccard_distance({1,2},{2})==0.5",
        "assert jaccard_distance(set(),{2})==1",
    ],
}
PUBLIC = {k: {str(i): line for i, line in enumerate(v)} for k, v in PUBLIC.items()}
HIDDEN = {
    "toolz": """for seq in ([3,5,8],{0:7,1:11,2:4}):
 for ind in ([0],[2,1],[1,2,1],[],[2,0,7,0],7):
  for d in (None,99):
   assert get(ind,seq,d)==reference(ind,seq,d)
 assert get([2,0,2],seq)==reference([2,0,2],seq)
""",
    "more": """for length in range(9):
 for n in range(1,5):
  for m in ['ignore','fill','strict','nonsense']:
   def trial(f):
    try:return list(f(iter(range(length)),n,m,-5))
    except ValueError:return 'error'
   assert trial(grouper)==trial(reference)
""",
    "boltons": """for i in range(64):
 a=[j for j in range(6) if i>>j&1]
 for b in (a[::-1],a+a):
  for s in (True,False):assert format_int_list(b,'|',':',s)==reference(b,'|',':',s)
""",
    "django": """for n in range(8):
 for w in ['&',5,'']:
  assert get_text_list(list(range(n)),w)==reference(list(range(n)),w)
""",
    "river": """for x in [{},{1:2,2:-4},{2:0,3:5}]:
 for y in [{},{2:2,3:-9},{'b':1}]:
  for p in (1,2,3,7):assert abs(minkowski_distance(x,y,p)-reference(x,y,p))<1e-10
""",
    "mlxtend": """for x in ([1,1,1],[0,2,3],[3,2,1]):
 for y in ([0,0,1],[1,1,1],[2,3,2]):
  for b in (True,False):
   for p in (1,2,3):assert np.array_equal(confusion_matrix(x,y,b,p), reference(x,y,b,p))
try:confusion_matrix([1],[1,2])
except AttributeError:pass
else:raise AssertionError
""",
    "sklearn": """for a in ([[2,2,1],[3,2,1]],[[1,2,3],[3,2,1]]):
 for w in (1,[[3,2,1],[1,1,5]]):
  for axis in (0,1,None):
   actual=weighted_mode(a,w,axis=axis)
   expected=reference(a,w,axis=axis)
   assert len(actual)==2 and all(np.array_equal(i,j) for i,j in zip(actual,expected))
""",
    "nltk": """for i in range(16):
 for j in range(16):
  if i|j:
   x,y=({a for a in range(4) if n>>a&1} for n in (i,j))
   assert abs(jaccard_distance(x,y)-reference(x,y))<1e-10
""",
}
