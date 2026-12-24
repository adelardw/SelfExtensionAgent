"""Fresh release targets. Extract only the changed Python callable for grading."""

from experiments.case_witness.tasks import Body, r

CASES = {
    "prefix": Body(
        "sympy",
        "swe",
        "sympy/utilities/iterables.py",
        "sympy/utilities/tests/test_iterables.py",
        "common_prefix",
        "",
        (("if not all(seqs):", "if not any(seqs):"), ("i += 1", "i += 0")),
        "Restore common_prefix for one or more sequences. Return the longest shared initial subsequence in the first sequence's type. Any empty input gives an empty list.",
    ),
    "expmean": Body(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "log_sum_2_exp",
        "",
        (
            ("exp(b - a)", "exp(a - b)"),
            (
                "return b + math.log((1 + math.exp(a - b)) / 2)",
                "return b + math.log((1 + math.exp(a - b)) / 4)",
            ),
        ),
        "Repair log_sum_2_exp for real inputs. Compute the natural logarithm of the arithmetic mean of their exponentials stably, including inputs of large magnitude.",
    ),
    "stream": Body(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "peekn",
        "",
        (
            ("take(n, iterator)", "take(n+1, iterator)"),
            ("iter(peeked)", "iter(peeked[1:])"),
        ),
        "Repair peekn. Return a tuple containing up to n initial values and an iterator yielding the entire original source. Support one-shot and infinite iterators, consuming no more than n items before returning.",
    ),
    "count": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_false",
        "theorem countP_false : (countP fun (_ : α) => false) = Function.const _ 0 := by\n",
        "\n@[simp] theorem countP_map",
        (("  funext l\n  simp\n", "  rfl\n"),),
        "Restore countP_false in Lean's original prelude using existing imports and ordinary tactics. Preserve the theorem statement, without admissions.",
    ),
    "axes": Body(
        "sklearn",
        "ml",
        "sklearn/utils/extmath.py",
        "sklearn/utils/tests/test_extmath.py",
        "_deterministic_vector_sign_flip",
        "",
        (
            ("np.argmax(np.abs(u), axis=1)", "np.argmax(u, axis=1)"),
            ("u *= signs", "u = u * signs"),
        ),
        "Repair _deterministic_vector_sign_flip. Orient each row in place so the first entry with maximum absolute value is nonnegative. Return the same array.",
    ),
    "camel": Body(
        "boltons",
        "swe",
        "boltons/strutils.py",
        "tests/test_strutils.py",
        "under2camel",
        "",
        (("w.capitalize()", "w.upper()"), ("or '_'", "or ''")),
        "Fix under2camel. Concatenate capitalized underscore-separated words. Preserve each empty field as one underscore, including leading and trailing fields.",
    ),
    "cycle": Body(
        "networkx",
        "swe",
        "networkx/utils/misc.py",
        "networkx/utils/tests/test_misc.py",
        "pairwise",
        "",
        (("if not cyclic:", "if cyclic:"), ("chain(b, (first,))", "chain(b, ())")),
        "Repair pairwise. Iterate over adjacent ordered pairs of a one-shot iterable. In cyclic mode include the pair from last to first, including singleton self-pairs. Empty inputs yield no pairs.",
    ),
    "labels": Body(
        "mlxtend",
        "ml",
        "mlxtend/evaluate/accuracy.py",
        "mlxtend/evaluate/tests/test_accuracy.py",
        "accuracy_score",
        "",
        (
            ("predicted_temp == pos_label", "predicted_temp == 1"),
            ("positive_labels = y_target == c", "positive_labels = y_predicted == c"),
        ),
        "Repair accuracy_score on nonempty NumPy label vectors. Binary compares membership in the provided positive class. Balanced accuracy averages recall over true classes. Preserve normalized and count modes for standard and binary, average mode and error behavior.",
    ),
    "wrap": Body(
        "django",
        "swe",
        "django/utils/text.py",
        "tests/utils_tests/test_text.py",
        "wrap",
        "",
        (
            ("break_on_hyphens=False", "break_on_hyphens=True"),
            ('result.append("")', 'result.append(" ")'),
        ),
        "Fix wrap. Wrap each existing line independently at width using textwrap without splitting long or hyphenated words. Preserve empty lines, whitespace-only lines and a final newline.",
    ),
    "sizeof": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/BasicAux.lean",
        "List.sizeOf_lt_of_mem",
        "theorem sizeOf_lt_of_mem [SizeOf α] {as : List α} (h : a ∈ as) : sizeOf a < sizeOf as := by\n",
        "\n/-- This tactic, added",
        (
            (
                "  induction h with\n  | head => simp +arith\n  | tail _ _ ih => exact Nat.lt_trans ih (by simp +arith)\n",
                "  rfl\n",
            ),
        ),
        "Restore sizeOf_lt_of_mem in Lean's original prelude with ordinary tactics. Keep binders and imports fixed. No admissions.",
    ),
    "editgrid": Body(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "_edit_dist_init",
        "",
        (("lev[i][0] = i ", "lev[i][0] = 0 "), ("lev[0][j] = j ", "lev[0][j] = j+1 ")),
        "Restore _edit_dist_init for positive dimensions. Build a Levenshtein workspace with independent rows, prefix lengths along each boundary starting at zero, and zero interior cells.",
    ),
    "derivative": Body(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "polynomial_derivative",
        "",
        (
            ("reversed(range(1, n))", "range(0, n)"),
            ("map(mul, coefficients, powers)", "map(mul, coefficients[1:], powers)"),
        ),
        "Fix polynomial_derivative for descending powers. Preserve the order of terms, leading zero coefficients and numeric types. The derivative of empty or constant input has no coefficients.",
    ),
}

SETUP = {
    "sympy": "",
    "river": "import math\n",
    "toolz": "import itertools\ndef take(n,seq):return itertools.islice(seq,n)\n",
    "sklearn": "import numpy as np\n",
    "boltons": "",
    "networkx": "import itertools\nfrom itertools import chain,tee\n",
    "mlxtend": "import numpy as np\ndef _compute_metric(x,y,normalize=True):return (x==y).mean() if normalize else (x==y).sum()\n",
    "django": "import textwrap\n",
    "nltk": "",
    "more": "from operator import mul\n",
}

PUBLIC = {
    "sympy": [
        "assert common_prefix([1],[2])==[]",
        "assert common_prefix([2,4])==[2,4]",
        "assert common_prefix([1],[1,2])==[1]",
        "assert common_prefix('abc','')==[]",
    ],
    "river": [
        "assert log_sum_2_exp(0,0)==0",
        "assert log_sum_2_exp(-3,-3)==-3",
        "assert abs(log_sum_2_exp(math.log(3),0)-math.log(2))<1e-10",
        "assert log_sum_2_exp(3,2)==log_sum_2_exp(2,3)",
    ],
    "toolz": [
        "assert peekn(2,[])[0]==()",
        "assert peekn(3,[7])[0]==(7,)",
        "assert peekn(2,[3,1,7])[0]==(3,1)",
        "assert list(peekn(1,iter([5,2]))[1])==[5,2]",
    ],
    "sklearn": [
        "assert _deterministic_vector_sign_flip(np.array([[2,1]])).tolist()==[[2,1]]",
        "assert _deterministic_vector_sign_flip(np.array([[0,0]])).tolist()==[[0,0]]",
        "assert _deterministic_vector_sign_flip(np.array([[-3,1]])).tolist()==[[3,-1]]",
        "x=np.array([[-3]]);assert _deterministic_vector_sign_flip(x) is x",
    ],
    "boltons": [
        "assert under2camel('a_b')=='AB'",
        "assert under2camel('2')=='2'",
        "assert under2camel('foo_BAR')=='FooBar'",
        "assert under2camel('_a')=='_A'",
    ],
    "networkx": [
        "assert list(pairwise([]))==[]",
        "assert list(pairwise([2]))==[]",
        "assert list(pairwise('ab',True))==[('a','b'),('b','a')]",
        "assert list(pairwise([5],True))==[(5,5)]",
    ],
    "mlxtend": [
        "assert accuracy_score([1],[1])==1",
        "assert accuracy_score([1,0],[1,1],normalize=False)==1",
        "assert accuracy_score([2,0],[2,0],'binary',2)==1",
        "assert accuracy_score(np.array([1,1,0]),np.array([1,0,0]),'balanced')==0.75",
    ],
    "django": [
        "assert wrap('a b',1)=='a\\nb'",
        "assert wrap('',2)==''",
        "assert wrap('a-b',2)=='a-b'",
        "assert wrap('abc\\n',4)=='abc\\n'",
    ],
    "nltk": [
        "assert len(_edit_dist_init(3,2))==3",
        "assert _edit_dist_init(2,2)[1][1]==0",
        "assert _edit_dist_init(3,1)[2][0]==2",
        "assert _edit_dist_init(1,3)[0]==[0,1,2]",
    ],
    "more": [
        "assert polynomial_derivative([])==[]",
        "assert polynomial_derivative([1])==[]",
        "assert polynomial_derivative([3,5])==[3]",
        "assert polynomial_derivative([1,2,3])==[2,2]",
    ],
}
PUBLIC = {
    k: {str(i): line for i, line in enumerate(lines)} for k, lines in PUBLIC.items()
}

HIDDEN = {
    "sympy": """for seq in (list, tuple, str):
 for x in ('','a','abb','acc','aadc'):
  for y in ('','a','ab','abc','aadc'):
   for z in ('','a','aba','aa'):
    args=list(map(seq,[x,y,z]))
    assert common_prefix(*args)==reference(*args)
""",
    "river": """for x in (-1000.,-333.,0.,1.,1000.):
 for y in (-999.,-200.,0.,1.,333.,1000.):
  assert abs(log_sum_2_exp(x,y)-reference(x,y))<1e-10
""",
    "toolz": """for k in range(6):
 for n in range(7):
  def observe(fn):
   source=iter(range(k))
   result,tail=fn(n,source)
   assert iter(tail) is tail
   return result,list(tail)
  assert observe(peekn)==observe(reference)
def bounded():
 yield 4
 yield 2
 raise AssertionError
assert peekn(2,bounded())[0]==(4,2)
""",
    "sklearn": """for rows in ([[-1,1,1],[1,-1,1],[0,0,0]],[[1,0,-9],[-8,-7,7]],[[0,-2.5],[1,-3.5]]):
 x=np.array(rows)
 expected=reference(x.copy())
 assert _deterministic_vector_sign_flip(x) is x
 assert np.array_equal(x,expected)
""",
    "boltons": """for x in ('','_', 'a','abc', 'ZZ', '3X', 'café'):
 for y in ('','_b', 'FOO', '__', 'a4'):
  assert under2camel(x+'_'+y)==reference(x+'_'+y)
""",
    "networkx": """for n in range(9):
 for cyclic in (True,False):
  assert list(pairwise(iter(range(n)),cyclic))==list(reference(iter(range(n)),cyclic))
def bounded():
 yield 1
 yield 3
 raise AssertionError
for c in (True,False):assert next(iter(pairwise(bounded(),c)))==(1,3)
""",
    "mlxtend": """for x in ([2,1,2,0],[1,1,1,1],[0,0,0,1]):
 for y in ([1,2,2,0],[0,0,0,0],[2,2,2,2]):
  for method in ('standard','average','balanced','binary'):
   for norm in (True,False):
    args=(np.array(x),np.array(y),method,x[0],norm)
    assert np.isclose(accuracy_score(*args),reference(*args))
for args in (([1],[1,2]),([2],[1],'binary')):
 try:accuracy_score(*args)
 except AttributeError:pass
 else:raise AssertionError
""",
    "django": """for s in ('  ','a-b c','abc-def-ghi','a\\n\\n  \\n','\\r\\n','a long word','\\t z'):
 for n in range(1,9):assert wrap(s,n)==reference(s,n)
""",
    "nltk": """for m in range(1,7):
 for n in range(1,9):
  x=_edit_dist_init(m,n)
  assert x==reference(m,n)
  assert len({id(row) for row in x})==m
""",
    "more": """from fractions import Fraction
from decimal import Decimal
for t in (int,complex,Decimal,Fraction):
 for n in range(9):
  x=tuple(t(i-2) for i in range(n))
  actual=polynomial_derivative(x)
  assert actual==reference(x)
  assert all(type(v)==t for v in actual)
""",
}
