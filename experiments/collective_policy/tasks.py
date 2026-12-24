"""New release targets. Each Python regression has two separable public failures."""

from random import Random

from experiments.case_witness.tasks import Body, r

CASES = {
    "suffix": Body(
        "django",
        "swe",
        "django/utils/text.py",
        "tests/utils_tests/test_text.py",
        "add_truncation_text",
        "",
        (
            ('{"truncated_text": text}', '{"truncated_text": ""}'),
            ("if text.endswith(truncate):", "if text.startswith(truncate):"),
        ),
        "Fix add_truncation_text. Use the localized default template if missing. Interpolate the named truncated_text placeholder when present, otherwise append the literal suffix exactly once.",
    ),
    "curve": Body(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "sigmoid",
        "",
        (("x < -30", "x < -3"), ("x > 30", "x > 3")),
        "Restore sigmoid. Compute the logistic function on the closed interval [-30,30]. Outside it return exact zero below or one above, without risking overflow.",
    ),
    "equal": Body(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "all_equal",
        "",
        (
            ("groupby(iterable, key)", "groupby(iterable)"),
            (
                "        return True\n    return True",
                "        return True\n    return False",
            ),
        ),
        "Restore all_equal for single-pass sources. Empty and singleton inputs are true. Use the optional key to compare projected elements. Stop on the first mismatch.",
    ),
    "cons": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_cons",
        "theorem countP_cons {a : α} {l : List α} : countP p (a :: l) = countP p l + if p a then 1 else 0 := by\n",
        "\n@[simp] theorem countP_singleton",
        (("  by_cases h : p a <;> simp [h]\n", "  rfl\n"),),
        "Restore countP_cons using the current Lean prelude only. Keep the theorem statement fixed, no admissions.",
    ),
    "cumsum": Body(
        "sklearn",
        "ml",
        "sklearn/utils/extmath.py",
        "sklearn/utils/tests/test_extmath.py",
        "stable_cumsum",
        "",
        (
            ("np.cumsum(arr, axis=axis", "np.cumsum(arr, axis=None"),
            ("dtype=np.float64)\n    expected", "dtype=np.float32)\n    expected"),
        ),
        "Fix stable_cumsum. Compute cumulative sums in float64 along the given axis, flattening only when axis is None. Preserve the final stability check, NaN handling and warning.",
    ),
    "highest": Body(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "topk",
        "",
        (
            ("key = getter(key)", "key = getter(key + 1)"),
            ("heapq.nlargest", "heapq.nsmallest"),
        ),
        "Repair topk to extract up to k largest items in descending stable order as a tuple from a stream. Preserve callable keys and field selectors through getter, using O(k) auxiliary storage.",
    ),
    "winkler": Body(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "jaro_winkler_similarity",
        "",
        (
            (
                "else:\n            break",
                "else:\n            continue",
            ),
            ("if l == max_l:", "if l > max_l:"),
        ),
        "Restore jaro_winkler_similarity. Add the common-prefix bonus l*p*(1-Jaro) to Jaro similarity. Stop counting prefix characters at the first mismatch or positive max_l. Preserve the warning.",
    ),
    "palindrome": Body(
        "sympy",
        "swe",
        "sympy/utilities/iterables.py",
        "sympy/utilities/tests/test_iterables.py",
        "is_palindromic",
        "",
        (("slice(i, j)", "slice(0, j)"), ("(j - i)//2", "(j - i)//2 - 1")),
        "Restore is_palindromic to check if the specified slice equals its reversal. Support ordinary Python slice bounds, even and odd lengths and empty slices. Use constant extra memory.",
    ),
    "filter": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.countP_filter",
        "theorem countP_filter {l : List α} :\n    countP p (filter q l) = countP (fun a => p a && q a) l := by\n",
        "\n@[simp] theorem countP_true",
        (("  simp only [countP_eq_length_filter, filter_filter]\n", "  rfl\n"),),
        "Restore countP_filter within the existing Lean prelude, preserving binders and imports. Prove the statement without admissions.",
    ),
}


def dependency(repo, start, end):
    """Use only the original release's helper, never the target implementation."""
    (case,) = [c for c in CASES.values() if c.repo == repo]
    source = (r.sources.tree(repo) / case.target).read_text()
    i = source.index(start)
    return source[i : source.index(end, i)]


SETUP = {
    "django": "def pgettext(context, message):return message\n",
    "river": "import math\n",
    "more": "from itertools import groupby\n",
    "sklearn": "import numpy as np, warnings\n",
    "toolz": "import heapq,operator\n"
    + dependency("toolz", "def getter(index):", "def join(leftkey"),
    "nltk": "import warnings\n"
    + dependency(
        "nltk", "def jaro_similarity(s1, s2):", "def jaro_winkler_similarity("
    ),
    "sympy": "",
}

PUBLIC = {
    "django": [
        "assert add_truncation_text('a','..')=='a..'",
        "assert add_truncation_text('','!')=='!'",
        "assert add_truncation_text('go')=='go…'",
        "assert add_truncation_text('hey..','..')=='hey..'",
    ],
    "river": [
        "assert sigmoid(0)==0.5",
        "assert sigmoid(1000)==1",
        "assert abs(sigmoid(-4)-1/(1+math.exp(4)))<1e-10",
        "assert abs(sigmoid(4)-1/(1+math.exp(-4)))<1e-10",
    ],
    "more": [
        "assert all_equal('aaaa')",
        "assert not all_equal(iter([1,1,2]))",
        "assert all_equal('Aa',str.casefold)",
        "assert all_equal([])",
    ],
    "sklearn": [
        "assert stable_cumsum([1,2]).tolist()==[1,3]",
        "assert stable_cumsum([0]).shape==(1,)",
        "assert stable_cumsum([1]).dtype==np.float64",
        "assert stable_cumsum([[1,2],[3,4]],axis=0).tolist()==[[1,2],[4,6]]",
    ],
    "toolz": [
        "assert topk(0,[4])==()",
        "assert topk(1,[])==()",
        "assert topk(1,[2,4,1])==(4,)",
        "assert topk(1,iter([(7,)]),0)==((7,),)",
    ],
    "nltk": [
        "assert jaro_winkler_similarity('abc','abc')==1",
        "assert jaro_winkler_similarity('aabb','xxcc')==0",
        "assert jaro_winkler_similarity('abcd','xbcd')==jaro_similarity('abcd','xbcd')",
        "a='abcde';b='abcdx';j=jaro_similarity(a,b);assert abs(jaro_winkler_similarity(a,b,max_l=1)-(j+0.1*(1-j)))<1e-12",
    ],
    "sympy": [
        "assert is_palindromic('abba')",
        "assert is_palindromic('')",
        "assert is_palindromic('abzz',2)",
        "assert not is_palindromic([1,2])",
    ],
}
# Rotate positions deterministically before inference. No check ID predicts a defect.
for repo, examples in PUBLIC.items():
    Random("collective-policy-v1/" + repo).shuffle(examples)
PUBLIC = {k: {str(i): s for i, s in enumerate(seq)} for k, seq in PUBLIC.items()}

HIDDEN = {
    "django": """for text in ('','more','??data','end??','…','x\\ny'):
 for hint in (None,'…','??','', '(%(truncated_text)s)', '%(truncated_text)s/%(truncated_text)s'):
  assert add_truncation_text(text,hint)==reference(text,hint)
""",
    "river": """for k in range(-72,73):
 x=k/2
 assert abs(sigmoid(x)-reference(x))<1e-15
for x in (1000,-1000):assert sigmoid(x)==reference(x)
""",
    "more": """from itertools import product
for n in range(5):
 for a in product('aAb',repeat=n):
  for key in (None,str.lower):
   assert all_equal(iter(a),key)==reference(iter(a),key)
def limited():
 yield 1
 yield 2
 raise AssertionError
assert not all_equal(limited())
""",
    "sklearn": """for x in (np.array([[1.,-2.,np.nan],[3.,5.,4.]]),np.array([[1e8,1,-1e8],[0,2,4]])):
 for axis in (None,0,1,-1):
  actual=stable_cumsum(x,axis=axis)
  assert actual.dtype==np.float64 and np.array_equal(actual,reference(x,axis=axis),equal_nan=True)
with warnings.catch_warnings(record=True) as seen:
 warnings.simplefilter('always')
 stable_cumsum([1e16,1,1,1,1,1,1,-1e16],rtol=0,atol=0)
 assert any(w.category is RuntimeWarning for w in seen)
""",
    "toolz": """for data in ([(1,4),(1,8),(2,0),(7,1)],[],[(3,1)]):
 for k in (0,1,3,7):
  for key in (None,0,1,[1,0],lambda u:-u[0]):
   assert topk(k,iter(data),key)==reference(k,iter(data),key)
""",
    "nltk": """for a in ('','a','ACCA','abba','distance','fizz'):
 for b in ('acca','abcc','distant','abc',''):
  for l in (1,2,4):
   for p in (0,0.07,0.2):
    assert abs(jaro_winkler_similarity(a,b,p,l)-reference(a,b,p,l))<1e-12
with warnings.catch_warnings(record=True) as seen:
 warnings.simplefilter('always')
 jaro_winkler_similarity('abc','abd',0.5,4)
 assert seen
""",
    "sympy": """from itertools import product
for length in range(7):
 for sequence in product([0,1],repeat=length):
  for i in (-8,-1,0,1,3,9):
   for j in (None,-3,1,2,8):
    assert is_palindromic(sequence,i,j)==reference(sequence,i,j)
""",
}
