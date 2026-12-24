"""Fresh tasks on pinned package sources. No solutions supplied and no model access to the second check."""

import argparse
import asyncio
from unittest.mock import patch

from . import paired
from .projects import PROJECTS, grade, tree

CASES = {
    "idna": (
        "3.11",
        "idna/intranges.py",
        "In idna/intranges.py make intranges_from_list produce canonical non-overlapping maximal runs even for duplicate inputs. Preserve encoded intervals, membership, input order in the caller's object and the existing API.",
        """from idna.intranges import intranges_from_list as runs
def test_same_set():
    assert runs([4,3,4,5,7,3]) == runs([3,4,5,7]), "Duplicate integers must not split runs"
""",
        """from idna.intranges import intranges_from_list as runs, intranges_contain
import random
rng=random.Random(741)
for n in range(90):
    values=[rng.randrange(40) for _ in range(n)]
    before=values.copy()
    actual=runs(values)
    assert isinstance(actual,tuple) and before==values
    expected=set(values)
    start=[x for x in sorted(expected) if x-1 not in expected]
    end=[x+1 for x in sorted(expected) if x+1 not in expected]
    assert actual==tuple((l<<32)|r for l,r in zip(start,end))
    assert all(intranges_contain(x,actual)==(x in expected) for x in range(42))
""",
    ),
    "requests": (
        "2.34.2",
        "requests/hooks.py",
        "In requests/hooks.py change dispatch_hook so callbacks registered or removed by a running callback affect only future dispatches. Respect order, duplicates, keyword forwarding, single callable and iterable inputs, None as no replacement and propagation of exceptions. Keep public signatures.",
        """from requests.hooks import dispatch_hook
def test_delayed():
    hooks=[]
    def first(x):
        hooks.append(lambda x:x+1)
        return x*2
    hooks.append(first)
    assert dispatch_hook('response',{'response':hooks},3)==6
""",
        """from requests.hooks import dispatch_hook as run
seen=[]
def change(x,**kw):
    seen.append(x)
    listeners.clear()
    return 0
def keep(x,**kw):
    assert kw==dict(k=2)
    seen.append(x)
listeners=[change,keep,keep]
hooks={'response':listeners}
assert run('response',hooks,5,k=2)==0 and seen==[5,0,0]
assert run('response',hooks,7)==7
assert run('r',{'r':lambda x:x-1},1)==0
assert run('r',{'r':iter([abs,lambda x:x+1])},-4)==5
assert run('r',None,4)==4
def raises(x):
    raise LookupError()
try: run('r',{'r':[raises]},1)
except LookupError: pass
else: raise AssertionError
""",
    ),
}


async def main(live, receipts=False, impact=False):
    with patch.dict(PROJECTS, CASES, clear=True):
        for name, (_, _, _, _, hidden) in CASES.items():
            baseline = await grade(tree(name), hidden)
            if baseline != [1, 1]:
                raise RuntimeError(f"Bad baseline {name} {baseline}")
        await paired.main(live, receipts=receipts, impact=impact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--receipts", action="store_true")
    parser.add_argument("--impact", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.live, args.receipts, args.impact))
