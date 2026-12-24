"""One blocked trial of compact edits vs the preceding diversity portfolio."""

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from experiments.diverse_swarm import run as d

from . import releases

DATA = Path(__file__).resolve().parent / "trial"
CASES = {
    "group": d.r.FunctionFault(
        "toolz",
        "swe",
        "toolz/itertoolz.py",
        "toolz/tests/test_itertoolz.py",
        "    is_no_default = init == no_default\n",
        "\n\ndef iterate(",
        (("if k not in d:", "if k in d:"), ("binop(d[k], item)", "binop(item, d[k])")),
        "Repair reduceby to perform a left fold per group in one pass. Preserve callable and field keys. Use the first item exactly once when no initial accumulator is supplied, otherwise support both a constant and a fresh factory per group.",
    ),
    "distance": d.r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "    last_left_t = _last_left_t_init(sigma)\n",
        "\n\ndef _edit_dist_backtrace(",
        (
            ("last_right_buf = j", "last_right_buf = i"),
            ("substitution_cost=substitution_cost,", "substitution_cost=1,"),
        ),
        "Fix edit_distance for weighted character substitutions and optional unrestricted transpositions. Maintain correct previous-match coordinates and preserve insertion and deletion costs and the existing helpers.",
    ),
    "succ": d.r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/FinRange.lean",
        "List.finRange_succ",
        "theorem finRange_succ {n} : finRange (n+1) = 0 :: (finRange n).map Fin.succ := by\n",
        "\ntheorem finRange_succ_last",
        (("  apply List.ext_getElem; simp; intro i; cases i <;> simp\n", "  rfl\n"),),
        "Restore the proof of finRange_succ in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}


def helpers():
    text = (d.r.sources.tree("nltk") / CASES["distance"].target).read_text()
    return text[text.index("def _edit_dist_init(") : text.index("def edit_distance(")]


PUBLIC = {
    "toolz": """assert reduceby(lambda x:x%2,lambda a,b:a-b,iter([5,2,1,6]))=={1:4,0:-4}
assert reduceby(lambda x:x%2,lambda a,b:a+b,[1,2],10)=={1:11,0:12}
""",
    "nltk": """assert edit_distance('ab','ac',2)==2
assert edit_distance('ab','ba',1,True)==1
""",
}
HIDDEN = {
    "toolz": """from itertools import product
for n in range(6):
 for seq in product((1,2,3),repeat=n):
  for args in [(),(0,),(5,)]:
   op=lambda a,b:a*3-b
   f=lambda a:a%2
   assert reduceby(f,op,iter(seq),*args)==reference(f,op,seq,*args)
def add(a,b):
 a.append(b[1])
 return a
rows=[('a',1),('b',2),('a',3)]
assert reduceby(0,add,iter(rows),list)=={'a':[1,3],'b':[2]}
""",
    "nltk": """import itertools
xs=[''.join(t) for i in range(5) for t in itertools.product('ab',repeat=i)]
for a,b,c,t in itertools.product(xs,xs,[1,2,4],[True,False]):
 assert edit_distance(a,b,c,t)==reference(a,b,c,t)
""",
}
original = d.manifest
previous = d.settings


def settings(arm, model):
    return {
        **previous(arm, model),
        "swarm_diversity": arm != "solo",
        "swarm_compact_edit": arm == "recursive",
    }


def manifest():
    m = original()
    m["scripts"]["repair_compact/run.py"] = d.r.field.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = m["criterion"].replace("Five releases", "Three releases")
    return m


@contextmanager
def inputs():
    setup = {
        "toolz": (
            "reduceby",
            "from operator import itemgetter as getter\nno_default='__no__default__'\n",
        ),
        "nltk": ("edit_distance", helpers()),
    }
    with patch.multiple(
        d,
        DATA=DATA,
        CASES=CASES,
        SETUP=setup,
        PUBLIC=PUBLIC,
        HIDDEN=HIDDEN,
        manifest=manifest,
        settings=settings,
        releases=releases,
    ):
        yield


async def main():
    if sys.argv[1:] == ["live", "--live"]:

        async def shard(i):
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "experiments.repair_compact.run", str(i), "--live"
            )
            return await process.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(4)))):
            raise RuntimeError("incomplete trial")
    else:
        if sys.argv[1:] == ["prepare"]:
            with patch.dict(d.r.sources.SOURCES, releases.RELEASES):
                for key in releases.RELEASES:
                    d.r.sources.prepare(key)
        with inputs():
            await d.main()


if __name__ == "__main__":
    asyncio.run(main())
