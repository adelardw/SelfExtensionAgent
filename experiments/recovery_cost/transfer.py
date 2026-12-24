"""Fresh replication after wave pricing. Disjoint requests. Keep each series separate."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from . import run as pilot
from .run import Case, run

ROOT = Path(__file__).parent.resolve() / "transfer_runs"
CASES = {
    "open_peak": Case(
        "algorithms",
        ("peaks.py",),
        """Implement peaks(x), counting index triples i < j < k with x[i] < x[j] > x[k]. Both inequalities strict. Use O(n log n) time or better. Implement slow(x) independently by enumerating triples.
peaks(x) == slow(x) for all integer lists.""",
        """from peaks import peaks, slow
assert peaks([1,4,4,2])==slow([1,4,4,2])==2
assert peaks([3,3,3])==0 and peaks([])==0""",
        """import itertools
for k in range(7):
 for a in itertools.product([-2,0,9],repeat=k):
  v=list(a)
  assert peaks(v)==slow(v)==sum(i<j>t for i,j,t in itertools.combinations(a,3))
  assert v==list(a)
assert peaks([0]*7000+[1]*7000+[0]*7000)==7000**3""",
    ),
    "distinct_cost": Case(
        "algorithms",
        ("weights.py",),
        """Implement weight(x) in O(n) expected time. Return the sum of the number of distinct values over all nonempty contiguous slices of x. Implement literal(x) independently by enumerating slices.
weight(x) == literal(x) for all integer lists.""",
        """from weights import weight,literal
assert weight([1,2,1])==literal([1,2,1])==9
assert weight([2,2,2])==6 and weight([])==0""",
        """import itertools
for k in range(7):
 for x in itertools.product([-4,0,5],repeat=k):
  v=list(x)
  assert weight(v)==literal(v)==sum(len(set(x[i:j])) for i in range(k) for j in range(i+1,k+1))
  assert v==list(x)
n=26000
assert weight(list(range(n)))==n*(n+1)*(n+2)//6""",
    ),
    "jump": Case(
        "algorithms",
        ("nearest.py",),
        """For each index find the positive distance to the next strictly smaller value to its right, wrapping once around a circle, or zero when absent. Implement distances(x) in O(n) and linear_scan(x) independently by trying each distance at each index.
distances(x) == linear_scan(x) for all integer lists.""",
        """from nearest import distances,linear_scan
assert distances([2,3,2,4])==linear_scan([2,3,2,4])==[0,1,0,1]
assert distances([1,2,2])==[0,2,1] and distances([])==[]""",
        """import itertools
for k in range(7):
 for a in itertools.product([-3,2,8],repeat=k):
  v=list(a)
  ref=[next((j for j in range(1,k) if (a+a)[i+j]<a[i]),0) for i in range(k)]
  assert distances(v)==linear_scan(v)==ref and v==list(a)
assert distances([3]*30000)==[0]*30000""",
    ),
    "sparse": Case(
        "project",
        ("pairs.py", "restore.py"),
        """In pairs.py implement pack(x) returning sorted (index, value) tuples for the nonzero entries of a list of integers, zero-based. In restore.py implement expand(n,pairs) reconstructing a list of length n. Validate n >= 0, strictly increasing indices in range, nonzero values. Raise ValueError for violations. Allow generators for pairs.""",
        """from pairs import pack
from restore import expand
assert pack([0,-3,0])==[(1,-3)]
assert expand(3,iter([(1,-3)]))==[0,-3,0]
try:expand(2,[(1,2),(1,3)])
except ValueError:pass
else:raise AssertionError""",
        """import itertools
for k in range(6):
 for a in itertools.product([-1,0,4],repeat=k):
  v=list(a)
  assert pack(v)==[(i,t) for i,t in enumerate(a) if t]
  assert expand(k,iter(pack(v)))==v and list(a)==v
for n,items in [(-1,[]),(0,[(0,1)]),(4,[(2,3),(0,1)]),(5,[(-1,1)]),(2,[(0,0)])]:
 try:expand(n,iter(items))
 except ValueError:pass
 else:raise AssertionError""",
    ),
    "cancel": Case(
        "project",
        ("normal.py", "concat.py"),
        """In normal.py implement reduce_seq(x) by repeatedly deleting adjacent equal pairs until no more remain. In concat.py import reduce_seq and implement link(x,y) by reducing both chunks first then cancelling across their boundary. Use linear time, no recursion. Return lists.
link(x,y) == reduce_seq(x+y) for all integer lists.""",
        """from normal import reduce_seq
from concat import link
assert reduce_seq([2,1,1,2])==[]
assert link([1,2,3],[3,2,5])==[1,5]
assert link([],[])==[]""",
        """import itertools
def reference(s):
 for i in range(len(s)-1):
  if s[i]==s[i+1]:return reference(s[:i]+s[i+2:])
 return s
for a in itertools.product([-1,0,1],repeat=6):
 x,y=list(a[:3]),list(a[3:])
 assert link(x,y)==reduce_seq(list(a))==reference(list(a))
 assert x+y==list(a)
u=list(range(60000))
assert link(u,u[::-1])==[]""",
    ),
    "lifo": Case(
        "project",
        ("ledger.py", "rollback.py"),
        """In ledger.py implement replay(ops) starting with an empty stack. A positive integer pushes that integer. Zero pops if possible, otherwise does nothing. Negative operations raise ValueError. Return final stack bottom first. In rollback.py import replay and implement undo(ops), returning the shortest list of extra operations that restores the stack just before the last operation. Return [] when there are no operations. Both functions must reject any negative operation with ValueError.""",
        """from ledger import replay
from rollback import undo
assert replay([0,5,3,0])==[5]
assert undo([0])==[] and undo([9,0])==[9] and undo([5])==[0]""",
        """import itertools
for n in range(6):
 for a in itertools.product([0,1,4],repeat=n):
  v=list(a)
  s=[]
  for t in a:
   prev=s[:]
   if t:s.append(t)
   elif s:s.pop()
  assert replay(v)==s
  assert undo(v)==([] if not a or prev==s else [0] if a[-1] else [prev[-1]])
  assert v==list(a)
for f in [undo,replay]:
 try:f([2,-1,0])
 except ValueError:pass
 else:raise AssertionError""",
    ),
    "smooth": Case(
        "science",
        ("smooth.py",),
        """Implement smooth(x), the natural log of the sum of the exponentials of a nonempty vector of finite real numbers. Stable on large positive and negative inputs. Relative tolerance 1e-7 or absolute 1e-9.""",
        """from smooth import smooth
assert abs(smooth([0.,0.])-0.6931471805599453)<1e-9
assert smooth([2000.])==2000.""",
        """from decimal import Decimal as D, localcontext
import math
with localcontext() as ctx:
 ctx.prec=70
 for a in [[-4000.]*4,[800.,799.,-400.],[0.001,-0.002],[-1e-12],[3.,5.,8.]]:
  ref=float(sum(D(str(t)).exp() for t in a).ln())
  assert math.isclose(smooth(a[:]),ref,rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "invnorm": Case(
        "science",
        ("invnorm.py",),
        """Implement shrink(x) computing x divided by the square root of one plus x squared for all finite floats. Relative tolerance 1e-7 or absolute 1e-9. Preserve the sign of nonzero inputs.
Reference: shrink(x) ~= x/sqrt(1+x*x) for all real numbers.""",
        """from invnorm import shrink
assert shrink(0.)==0
assert abs(shrink(-1.)+0.7071067811865475)<1e-9""",
        """import math
for x in [1e-220,-1e-200,1e305,-1e255,1.2,-4.,11.]:
 y=shrink(x)
 assert y*x>=0 and y!=0 and math.isclose(y,x/math.hypot(x,1),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "decay": Case(
        "science",
        ("integral.py",),
        """Implement area(x) returning the integral of exp(-x*t) for t between 0 and 1 inclusive for finite x >= 0. Return 1 at x=0. Relative tolerance 1e-7 or absolute 1e-9. Keep representable results positive.""",
        """from integral import area
assert area(0.)==1 and abs(area(1.)-0.6321205588285577)<1e-9""",
        """import math
for x in [1e-200,1e-18,1e-9,1e-4,0.3,1.,1e3,1e300]:
 y=area(x)
 assert y>0 and math.isclose(y,-math.expm1(-x)/x,rel_tol=1e-7,abs_tol=1e-9)""",
    ),
}


def study():
    stack = pilot.study()
    for name, value in (("CASES", CASES), ("ROOT", ROOT), ("SHARDS", 5)):
        stack.enter_context(patch.object(run, name, value))
    return stack


def manifest():
    frozen = pilot.manifest()
    frozen["scripts"]["recovery_cost/transfer.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Nine fresh task clusters. Two-sided sign test p < 0.05/3 and strictly positive per model and domain. No retries or exclusions."
    )
    frozen["preview"] = (
        "Reprice component waves, include pending references and defer incomplete projects. Only recovery differs. Do not pool with pilot."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                compile(c.public + "\n" + c.independent, "tests", "exec")
            run.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").exists():
            raise ValueError("prepare first")
        run.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await run.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("explicit --live required")
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.recovery_cost.transfer",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(run.SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: run.SHARDS]:
                await run.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
