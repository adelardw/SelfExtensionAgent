"""Blocked, single-attempt trial of verifier granularity and branch selection."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.repair_compact import run as pilot
from . import releases

d = pilot.d
r = d.r
DATA = Path(__file__).resolve().parent / "trial"
ARMS = ("solo", "previous", "recursive", "opaque")
CASES = {
    "stable": r.FunctionFault(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "    seen_add = seen.add\n    if key is None:\n",
        "\n\ndef isiterable(",
        (("seen_add(item)", "seen_add(None)"), ("seen_add(val)", "seen_add(item)")),
        "Fix unique to lazily emit the first element per equality class in stable order, using the optional key for comparisons. Support unhashable items when keys are hashable.",
    ),
    "filter": r.FunctionFault(
        "more",
        "swe",
        "more_itertools/recipes.py",
        "tests/test_recipes.py",
        "    kernel = tuple(kernel)[::-1]\n",
        "\n\ndef before_and_after(",
        (
            ("window.append(x)", "window.appendleft(x)"),
            ("repeat(0, n - 1)", "repeat(0, n)"),
        ),
        "Repair convolve to produce a causal full discrete convolution, consuming signal lazily. Preserve support for single-pass iterators.",
    ),
    "ordinal": r.FunctionFault(
        "boltons",
        "swe",
        "boltons/strutils.py",
        "tests/test_strutils.py",
        "    numstr, ext = str(number), ''\n",
        "\n\ndef cardinalize(",
        (
            ("numstr[-2] == '1'", "numstr[-2] == '2'"),
            ("return ext\n", "return numstr\n"),
        ),
        "Restore ordinalize including teen exceptions, negative numbers, suffix-only mode and non-digit endings.",
    ),
    "sparse": r.FunctionFault(
        "river",
        "ml",
        "river/utils/math.py",
        "river/utils/test_math.py",
        "    for (i, xi), ((j, k), ai) in itertools.product(x.items(), A.items()):\n",
        "\n\ndef matmul2d(",
        (("if i != j:", "if i != k:"), ("C.get(k, 0.0)", "C.get(j, 0.0)")),
        "Restore sparse row-vector times matrix dotvecmat. Sum all matching contributions by output column, retaining explicit zero results and omitting untouched columns.",
    ),
    "weighted": r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/scores.py",
        "nltk/test/unit/test_metrics.py",
        "    p = precision(reference, test)\n",
        "\n\ndef log_likelihood(",
        (
            ("p is None or r is None", "p is None and r is None"),
            ("alpha / p + (1 - alpha) / r", "alpha / r + (1 - alpha) / p"),
        ),
        "Restore weighted harmonic f_measure. Return None if either component undefined, zero if disjoint. Alpha weights reciprocal precision.",
    ),
    "lift": r.FunctionFault(
        "mlxtend",
        "ml",
        "mlxtend/evaluate/lift_score.py",
        "mlxtend/evaluate/tests/test_lift_score.py",
        "    pred_tmp = pred_tmp.T\n",
        "\n\ndef support(",
        (
            ("pred_tmp != positive_label", "pred_tmp != 1"),
            (
                "support(targ_tmp) * support(pred_tmp)",
                "support(targ_tmp) + support(pred_tmp)",
            ),
        ),
        "Restore lift_score for binary classifiers as joint support divided by the product of marginal supports. Preserve optional positive class remapping and vector validation.",
    ),
    "cancel": r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/BasicAux.lean",
        "List.append_cancel_left",
        "theorem append_cancel_left {as bs cs : List α} (h : as ++ bs = as ++ cs) : bs = cs := by\n",
        "\ntheorem append_cancel_right",
        (
            (
                "  induction as with\n  | nil => assumption\n  | cons a as ih =>\n    injection h with _ h\n    exact ih h\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of append_cancel_left in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}
PUBLIC = {
    "toolz": {
        "stable": "assert list(unique([2,1,2,1]))==[2,1]",
        "key": "assert list(unique(['a','z','abc'],len))==['a','abc']",
        "unhashable": "assert list(unique([[2],[2]],tuple))==[[2]]",
        "empty": "assert list(unique([]))==[]",
    },
    "more": {
        "direction": "assert next(convolve([1,2],[2,1]))==2",
        "tail": "assert list(convolve([1,2],[1,1]))==[1,3,2]",
        "single": "assert list(convolve([3],[2]))==[6]",
        "head": "assert next(convolve([1],[1]))==1",
    },
    "boltons": {
        "teens": "assert ordinalize(112)=='112th'",
        "suffix": "assert ordinalize(3,True)=='rd'",
        "normal": "assert ordinalize(4)=='4th'",
        "text": "assert ordinalize('a')=='a'",
    },
    "river": {
        "offdiag": "assert dotvecmat({0:2},{(0,2):3})=={2:6}",
        "sum": "assert dotvecmat({0:2,1:3},{(0,1):4,(1,1):5})=={1:23}",
        "diagonal": "assert dotvecmat({0:2},{(0,0):3})=={0:6}",
        "empty": "assert dotvecmat({},{(1,2):1})=={}",
    },
    "nltk": {
        "undefined": "assert f_measure(set(),{1}) is None",
        "weight": "assert abs(f_measure({1,2},{1},.25)-1/1.75)<1e-10",
        "zero": "assert f_measure({1},{2})==0",
        "equal": "assert f_measure({1},{1})==1",
    },
    "mlxtend": {
        "binary": "assert abs(lift_score([1,1,1,0],[1,0,0,1])-2/3)<1e-10",
        "positive": "assert abs(lift_score([2,2,0],[2,2,0],positive_label=2)-1.5)<1e-10",
        "disjoint": "assert lift_score([1,0],[0,1])==0",
        "length": "try: lift_score([1],[1,1])\nexcept AttributeError: pass\nelse: raise AssertionError",
    },
}
HIDDEN = {
    "toolz": """from itertools import product, islice, count
for s in product(range(4),repeat=5):
 for k in (None,lambda v:v%2):
  assert list(unique(iter(s),k))==list(reference(iter(s),k))
assert list(islice(unique(count()),3))==[0,1,2]""",
    "more": """from itertools import product, count, islice
for k in [(1,),(-1,3,0),(2,-3),(1,2,3,4)]:
 for x in product(range(-1,2),repeat=4):
  assert list(convolve(iter(x),iter(k)))==list(reference(x,k))
assert list(islice(convolve(count(),[2,3]),3))==[0,2,7]""",
    "boltons": """for n in [*range(-115,405),'03','', 'a1','-13']:
 for mode in [True,False]:
  assert ordinalize(n,mode)==reference(n,mode)""",
    "river": """for x in [{},{1:3,2:-3},{0:0,1:2},{'a':3}]:
 for A in [{(1,0):2,(2,0):2},{('a','b'):3},{(0,2):4,(1,2):1,(1,0):5},{(k,i):i-k for k in range(3) for i in range(4)}]:
  assert dotvecmat(x,A)==reference(x,A)""",
    "nltk": """for a in [set(),{1,2},{2},{1,2,3}]:
 for b in [set(),{1},{1,3,4}]:
  for w in [0,.1,.5,.75,1]:
   y=reference(a,b,w)
   z=f_measure(a,b,w)
   assert z is None if y is None else abs(y-z)<1e-12""",
    "mlxtend": """from itertools import product
for a in product([0,1],repeat=4):
 if not any(a): continue
 for b in [(1,0,0,0),(0,1,1,1)]:
  for mode in [True,False]:
   assert abs(lift_score(np.array(a),np.array(b),mode)-reference(np.array(a),np.array(b),mode))<1e-12
assert abs(lift_score([-1,1,1],[-1,1,1],positive_label=-1)-3)<1e-12""",
}


def setup():
    def source(name):
        c = CASES[name]
        return (r.sources.tree(c.repo) / c.target).read_text()

    n = source("weighted")
    m = source("lift")
    return {
        "toolz": ("unique", ""),
        "more": (
            "convolve",
            "from collections import deque\nfrom itertools import chain,repeat\nfrom math import sumprod as _sumprod\n",
        ),
        "boltons": (
            "ordinalize",
            "import string\n_ORDINAL_MAP={'1':'st','2':'nd','3':'rd'}\n",
        ),
        "river": ("dotvecmat", "import itertools\n"),
        "nltk": ("f_measure", n[n.index("def precision(") : n.index("def f_measure(")]),
        "mlxtend": (
            "lift_score",
            "import numpy as np\n" + m[m.index("def support(") :] + "\n",
        ),
    }


# Each shard runs just one assignment at a time.
current_arm = None


async def grade(c, body, root, full):
    if c.repo == "lean":
        return await r.base.LEAN_GRADE(c, body, root, full)
    r.repair.require_integrity()
    if not r.repair.valid(c, body):
        return {
            "ok": False,
            "output": "Invalid body. Preserve declarations and do not add imports.",
        }
    left, original, _, right = c.parts()
    try:
        program, fn = r.python_case(c, left + body + right)
    except (SyntaxError, ValueError):
        return {"ok": False, "output": "Invalid syntax or declaration."}
    checks = PUBLIC[c.repo].copy()
    if full:
        checks["heldout"] = HIDDEN[c.repo]
    ws = r.repair.Workspace(root, root / ".sea" / "logs", {})
    outcomes = {}
    try:
        for label, check in checks.items():
            code = program
            if label == "heldout":
                reference, _ = r.python_case(c, left + original + right)
                code = reference + "\nreference=" + fn + "\n" + program
            with TemporaryDirectory(dir=root) as tmp:
                case = Path(tmp)
                (case / "grade.py").write_text(
                    code + "\n" + check + "\nprint('FINISHED_TESTS')\n"
                )
                result = await ws.command(
                    [sys.executable, "-I", "-B", case.name + "/grade.py"],
                    timeout=8,
                    clean_room=True,
                )
                out = result["output"]
                if any(
                    s in out
                    for s in (
                        "sandbox_apply",
                        "sandbox-exec:",
                        "unavailable offline",
                        "ModuleNotFoundError:",
                    )
                ):
                    raise RuntimeError("checker unavailable " + out[-120:])
                if (
                    result.get("timed_out")
                    or result.get("truncated")
                    or result.get("denied")
                ):
                    return {
                        "ok": False,
                        "output": "Check interrupted",
                        "timed_out": True,
                    }
                outcomes[label] = bool(
                    result["ok"] and out.strip().endswith("FINISHED_TESTS")
                )
    finally:
        ws._scratch.cleanup()
    failures = [k for k, v in outcomes.items() if not v]
    answer = {
        "ok": not failures,
        "output": "AssertionError: " + ", ".join(failures)
        if failures
        else "FINISHED_TESTS",
    }
    if current_arm != "opaque" and not full:
        answer["case_outcomes"] = outcomes
    return answer


def settings(arm, model):
    return {
        **pilot.settings("solo" if arm == "solo" else "recursive", model),
        "swarm_branch_archive": arm == "recursive",
        "case_feedback": arm != "opaque",
    }


def manifest():
    m = pilot.manifest()
    m["scripts"]["branch_trial/run.py"] = r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = (
        "Exploratory. Delivery on held-out checks and public gate, by release. Require positive by domain and model against solo, previous and opaque with two-sided exact release sign p<.05/3 for each. All assignments count once. No exclusions or retries."
    )
    return m


@contextmanager
def inputs():
    with (
        patch.multiple(
            d,
            DATA=DATA,
            ARMS=ARMS,
            CASES=CASES,
            SETUP=setup(),
            PUBLIC=PUBLIC,
            HIDDEN=HIDDEN,
            manifest=manifest,
            settings=settings,
            releases=releases,
        ),
        patch.object(r, "grade", grade),
    ):
        yield


async def main():
    global current_arm
    args = sys.argv[1:]
    shards = 6
    if args == ["live", "--live"]:

        async def shard(i):
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.branch_trial.run", str(i), "--live"
            )
            return await p.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(shards)))):
            raise RuntimeError("incomplete trial")
    elif len(args) == 2 and args[0] in map(str, range(shards)) and args[1] == "--live":
        with inputs(), d.study():
            path = DATA / "manifest.json"
            if not path.exists():
                raise RuntimeError("prepare first")
            r.field.core.freeze(path, manifest())
            for job in [j for i in range(len(CASES)) for j in r.base.jobs(i)][
                int(args[0]) :: shards
            ]:
                current_arm = job[2]
                await r.repair.live(*job)
    elif args in (["prepare"], ["score"]):
        with inputs():
            await d.main()
    else:
        raise ValueError("prepare, live --live or score")


if __name__ == "__main__":
    asyncio.run(main())
