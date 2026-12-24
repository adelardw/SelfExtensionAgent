"""Fresh tasks, common bounded build and receipt policy, all four arms."""

import asyncio
import sys
from unittest.mock import patch

from . import full, run
from .tasks import Case

ROOT = run.BASE / "transfer_runs"
SHARDS = 6
CASES = {
    "triple": Case(
        "algorithms",
        ("triples.py",),
        """Implement triples(x) returning the number of index triples i < j < k with x[i] < x[j] < x[k], strictly increasing, for an integer list. O(n log n) or better. Implement brute(x) independently by enumerating triples on small lists.
triples(x) == brute(x) for all integer lists.""",
        """from triples import triples,brute
assert triples([3,1,2,4])==brute([3,1,2,4])==1""",
        """import itertools
for k in range(7):
 for a in itertools.product([-3,0,2],repeat=k):
  v=list(a)
  assert triples(v)==brute(v)==sum(x<y<z for x,y,z in itertools.combinations(a,3))
  assert tuple(v)==a
n=50000
assert triples(list(range(n)))==n*(n-1)*(n-2)//6
assert triples([0,1,2]*10000)==10000*10001*10002//6""",
    ),
    "shuffle": Case(
        "algorithms",
        ("interleave.py",),
        """Implement deal(x) which concatenates elements at even indices followed by elements at odd indices (zero based). Implement restore(x) the exact inverse. Both operate on a list of integers in linear time.
restore(deal(x)) == x for all integer lists.
deal(restore(x)) == x for all integer lists.""",
        """from interleave import deal,restore
assert deal([1,2,3,4])==[1,3,2,4] and restore([1,3,2,4])==[1,2,3,4]""",
        """for n in [*range(19),50001]:
 a=[i%17 for i in range(n)]
 b=a[::2]+a[1::2]
 x,y=a.copy(),b.copy()
 assert deal(x)==b and restore(y)==a and x==a and y==b""",
    ),
    "calendar": Case(
        "project",
        ("cycle.py", "offsets.py"),
        """In cycle.py implement split(n) returning the tuple (day,minute) for any signed integer minute offset, minute in 0..1439, and join(day,minute) giving the original n. In offsets.py import both and implement local(n,offset) returning split(n+offset), utc(pair,offset) reversing local, and back(n,offset) composing local then utc.
back(x,y) == x for all integers.
local(x,y) == split(x+y) for all integers.""",
        """from cycle import split,join
from offsets import local,utc,back
assert local(1440,1)==(1,1) and back(20,30)==20""",
        """for d in [-10**22,-5,-1,0,1,7,10**21]:
 for m in [0,1,59,60,1439]:
  for off in [-3000,-59,0,1,1800]:
   n=d*1440+m-off
   assert split(n+off)==local(n,off)==(d,m)
   assert join(d,m)==n+off and back(n,off)==utc((d,m),off)==n""",
    ),
    "spans": Case(
        "project",
        ("runs.py", "indices.py"),
        """In runs.py implement spans(x) converting an integer list into a list of triples (start,stop,value) for maximal equal runs with stop exclusive. In indices.py import spans and implement rebuild(triples) reconstructing an integer list, and boundaries(x) returning indices at which a new run starts (include 0 if nonempty).
rebuild(spans(x)) == x for all integer lists.
len(boundaries(x)) == len(spans(x)) for all integer lists.""",
        """from runs import spans
from indices import rebuild,boundaries
assert spans([1,1,2])==[(0,2,1),(2,3,2)]
assert boundaries([1,1,2])==[0,2]""",
        """import itertools
for k in range(8):
 for a in itertools.product((-1,0,2),repeat=k):
  v=list(a)
  b=[i for i in range(k) if not i or a[i]!=a[i-1]]
  r=[(i,j,a[i]) for i,j in zip(b,b[1:]+[k])]
  assert boundaries(v)==b and rebuild(r)==v and spans(v)==r and tuple(v)==a""",
    ),
    "norm": Case(
        "science",
        ("magnitude.py",),
        """Implement magnitude(x), the Euclidean norm of a nonempty list of finite floats. Handle very large and very small scales whenever the mathematical result is representable. Implement unit(x) returning the normalized list or a list of zeros at zero. Implement twice(x) returning a new list with every element doubled. ~= uses absolute 1e-9 or relative 1e-7.
magnitude(twice(x)) ~= 2*magnitude(x) for all nonempty real vectors.
unit(twice(x)) ~= unit(x) for all nonempty real vectors.""",
        """from magnitude import magnitude,unit,twice
assert magnitude([3.,4.])==5 and unit([0.])==[0.]""",
        """from decimal import Decimal,localcontext
import math
with localcontext() as ctx:
 ctx.prec=80
 for a in [[1e260,2e260],[1e-260,-1e-260],[0.,0.],[-1.],[1e100,2.,-3e100]]:
  t=sum(Decimal(v)**2 for v in a).sqrt()
  assert math.isclose(magnitude(a[:]),float(t),rel_tol=1e-12)
  v=unit(a[:])
  assert len(v)==len(a) and twice(a[:])==[2*u for u in a]
  assert all(math.isclose(i,float(Decimal(j)/t) if t else 0.,abs_tol=1e-13) for i,j in zip(v,a))""",
    ),
    "stablemean": Case(
        "science",
        ("moments.py", "pool.py"),
        """In moments.py implement stats(x) returning (count, mean, population variance) for a nonempty list of finite floats. In pool.py import stats and implement combine(a,b) for two such triples using a stable parallel variance formula. Implement pooled(x,y) combining statistics for two nonempty lists and merge(x,y) returning stats(x+y). Avoid cancellation on large offsets. ~= means abs 1e-9 or relative 1e-7.
pooled(x,y) ~= merge(x,y) for all nonempty real vectors.""",
        """from moments import stats
from pool import combine,pooled,merge
assert stats([0.,2.])==(2,1.,1.) and pooled([0.],[2.])==(2,1.,1.)""",
        """import math,statistics
for offset in [0.,1e8,-1e9]:
 for k in range(1,9):
  x=[offset+i*.5 for i in range(k)]
  y=[offset-1.,offset+.5,offset+2.]
  z=x+y
  truth=(len(z),statistics.mean(z),statistics.pvariance(z))
  for r in [stats(z[:]),combine(stats(x),stats(y)),pooled(x,y),merge(x,y)]:
   assert type(r) is tuple and len(r)==3
   assert all(math.isclose(i,j,rel_tol=1e-7,abs_tol=1e-9) for i,j in zip(r,truth))""",
    ),
}
previous = run.settings


def settings(arm, model):
    return {**previous(arm, model), "bounded_build": True, "check_receipt": True}


def study():
    from contextlib import ExitStack

    stack = ExitStack()
    for name, value in [
        ("CASES", CASES),
        ("ROOT", ROOT),
        ("Lab", full.Lab),
        ("settings", settings),
    ]:
        stack.enter_context(patch.object(run, name, value))
    return stack


def manifest():
    frozen = full.manifest()
    frozen["scripts"]["project_information/transfer.py"] = run.core.fingerprint(
        (run.BASE / "transfer.py").read_text()
    )
    frozen["preview"] = (
        "Fresh six-task exploratory transfer. Same bounded build and delivery for all arms, independent grading. No pooling."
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
                p = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.project_information.transfer",
                    str(i),
                    "--live",
                )
                return await p.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(SHARDS)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(SHARDS)):
            for job in list(run.jobs())[int(args[0]) :: SHARDS]:
                await run.attempt(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
