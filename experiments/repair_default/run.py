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
    "nested": d.r.FunctionFault(
        "toolz",
        "swe",
        "toolz/dicttoolz.py",
        "toolz/tests/test_dicttoolz.py",
        "    ks = iter(keys)\n",
        "\n\ndef get_in(",
        (
            ("dtemp.update(d)", "dtemp.update({})"),
            ("inner[k] = func(default)", "inner[k] = default"),
        ),
        "Restore update_in for existing and missing nested keys. Copy mappings along the path with the factory, keep siblings intact, and apply the function once to the leaf or default. Do not modify the input.",
    ),
    "similarity": d.r.FunctionFault(
        "nltk",
        "ml",
        "nltk/metrics/distance.py",
        "nltk/test/unit/test_distance.py",
        "    len_s1, len_s2 = len(s1), len(s2)\n",
        "\n\ndef jaro_winkler_similarity(",
        (
            ("and j not in flagged_2:", "and i not in flagged_2:"),
            ("matches - transpositions // 2", "matches - transpositions"),
        ),
        "Fix jaro_similarity for strings with repeated characters and transpositions. Keep the existing matching window, use each position at most once and count half the order mismatches rounded down. Preserve zero-match behavior.",
    ),
    "array": d.r.Fault(
        "lean",
        "lean",
        "src/Init/Data/List/ToArray.lean",
        "List.toArray_eq_iff",
        "theorem toArray_eq_iff {as : List α} {bs : Array α} : as.toArray = bs ↔ as = bs.toList := by\n",
        "\n-- We can't make this a",
        (("  cases bs\n  simp\n", "  rfl\n"),),
        "Restore the proof of toArray_eq_iff in the original Lean prelude. Keep imports and statement fixed and use no admissions.",
    ),
}


SETUP = {"toolz": ("update_in", ""), "nltk": ("jaro_similarity", "")}
PUBLIC = {
    "toolz": """assert update_in({'a':{'b':2,'c':4}},['a','b'],lambda x:x+1)=={'a':{'b':3,'c':4}}
assert update_in({},['x','y'],lambda x:x+1,0)=={'x':{'y':1}}
""",
    "nltk": """assert abs(jaro_similarity('MARTHA','MARHTA')-17/18)<1e-10
assert jaro_similarity('aa','bb')==0
""",
}
HIDDEN = {
    "toolz": """import collections,copy
for n in range(1,10):
 for m in range(1,n+1):
  d={m-1:42,'s':0}
  for k in reversed(range(m-1)): d={k:d,'s':k}
  if m<n: del_path=list(range(m-1))+['new']+list(range(m,n))
  else: del_path=list(range(n))
  seen=[]
  def add(x):
   seen.append(x)
   return x+1
  backup=copy.deepcopy(d)
  out=update_in(d,tuple(del_path),add,0,collections.OrderedDict)
  assert d==backup and len(seen)==1
  assert out==reference(backup,del_path,lambda x:x+1,0)
  for key in del_path:
   assert type(out) is collections.OrderedDict and out is not d
   out=out[key]
   d=d.get(key,{})
""",
    "nltk": """import itertools
xs=[''.join(t) for i in range(7) for t in itertools.product('ab',repeat=i)]
for a,b in itertools.product(xs,xs):
 assert abs(jaro_similarity(a,b)-reference(a,b))<1e-12
""",
}


def manifest():
    m = pilot.manifest()
    m["scripts"]["repair_default/run.py"] = d.r.field.core.fingerprint(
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
                sys.executable, "-m", "experiments.repair_default.run", str(i), "--live"
            )
            return await process.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(4)))):
            raise RuntimeError("incomplete trial")
    else:
        with inputs():
            await d.main()


if __name__ == "__main__":
    asyncio.run(main())
