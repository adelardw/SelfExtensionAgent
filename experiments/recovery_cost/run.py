"""New pairs on identical model, tools, contracts and ceilings. One generation per arm."""

import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.independent_references import run as previous
from experiments.project_information import full, run
from experiments.project_information.tasks import Case

ROOT = Path(__file__).parent.resolve() / "runs"
CASES = {
    "amplitude_gap": Case(
        "algorithms",
        ("window.py",),
        """Implement bounded(x) in O(n) time. Count nonempty contiguous windows with maximum minus minimum at most two. Implement naive(x) independently by listing windows. x is a list of integers.
bounded(x) == naive(x) for all integer lists.""",
        """from window import bounded,naive
assert bounded([1,4,2,2])==naive([1,4,2,2])==7
assert bounded([0,2,0,3])==7""",
        """import itertools
for k in range(7):
 for a in itertools.product([-2,0,2],repeat=k):
  v=list(a)
  assert bounded(v)==naive(v)==sum(max(a[i:j])-min(a[i:j])<=2 for i in range(k) for j in range(i+1,k+1))
  assert v==list(a)
assert bounded([5]*20000)==200010000""",
    ),
    "reverse_pairs": Case(
        "algorithms",
        ("ordering.py",),
        """Implement fast(x) counting pairs i < j where x[i] > 2*x[j], in O(n log n), and brute(x) by simple nested loops. Handle negative integers.
fast(x) == brute(x) for all integer lists.""",
        """from ordering import fast,brute
assert fast([1,3,2,3,1])==brute([1,3,2,3,1])==2
assert fast([-1,-1,-1])==3""",
        """import itertools
for k in range(7):
 for a in itertools.product([-3,0,1],repeat=k):
  v=list(a)
  assert fast(v)==brute(v)==sum(i>2*j for i,j in itertools.combinations(a,2))
  assert v==list(a)
assert fast([-2]*10000)==49995000""",
    ),
    "rotation": Case(
        "algorithms",
        ("rotate.py",),
        """Implement shift(x) returning the smallest index starting a lexicographically minimal cyclic rotation in O(n) time. The empty list has shift 0. Implement scan(x) by enumerating all rotations independently.
shift(x) == scan(x) for all integer lists.""",
        """from rotate import shift,scan
assert shift([2,1,2,1])==scan([2,1,2,1])==1
assert shift([1,1,0,1])==2 and shift([])==0""",
        """import itertools
for k in range(1,8):
 for a in itertools.product([-1,1,3],repeat=k):
  v=list(a)
  assert shift(v)==scan(v)==min(range(k),key=lambda j:a[j:]+a[:j])
  assert v==list(a)
assert shift([0,1]*20000)==0""",
    ),
    "abs_pairs": Case(
        "algorithms",
        ("distances.py",),
        """Implement gaps(x) returning the sum of absolute differences over all unordered pairs of indices in an integer list. O(n log n) or better. Implement baseline(x) by a direct double loop.
gaps(x) == baseline(x) for all integer lists.""",
        """from distances import gaps,baseline
assert gaps([2,-1,2])==baseline([2,-1,2])==6
assert gaps([])==0""",
        """import itertools
for k in range(6):
 for a in itertools.product([-9,-1,0,7],repeat=k):
  v=list(a)
  assert gaps(v)==baseline(v)==sum(abs(i-j) for i,j in itertools.combinations(a,2))
  assert v==list(a)
n=18000
assert gaps(list(range(n)))==n*(n-1)*(n+1)//6""",
    ),
    "intervals": Case(
        "project",
        ("cover.py", "duration.py"),
        """In cover.py implement merge(x) for a list of integer pairs (a,b) representing half-open spans with a <= b. Ignore empty spans. Return sorted tuples with overlapping OR touching spans merged. In duration.py import merge and implement length(x) returning total covered length, and implement slots(x) independently using a set on small spans.
For large spans call only length.""",
        """from cover import merge
from duration import length,slots
assert merge([(3,3),(3,7),(-1,3)])==[(-1,7)]
assert length([(3,5),(2,4)])==slots([(3,5),(2,4)])==3""",
        """import random
rng=random.Random(741)
for _ in range(100):
 v=[tuple(sorted(rng.sample(range(-24,25),2))) for j in range(rng.randrange(10))]
 v += [(3,3)]
 covered=set(i for a,b in v for i in range(a,b))
 out=merge(v[:])
 assert out==sorted(out) and all(a<b for a,b in out)
 assert all(p[1]<q[0] for p,q in zip(out,out[1:]))
 assert covered==set(i for a,b in out for i in range(a,b))
 assert length(v[:])==slots(v[:])==len(covered)
assert length([(1,10**15)])==10**15-1""",
    ),
    "codec": Case(
        "project",
        ("stuff.py", "unstuff.py"),
        """In stuff.py implement encode(x) replacing every 0 with [0,0] and every -1 with [0,1], preserving other integers. In unstuff.py implement decode(x), the inverse. Reject dangling 0, invalid escape code and unescaped -1 with ValueError.
decode(encode(x)) == x for all integer lists.""",
        """from stuff import encode
from unstuff import decode
assert encode([0,-1,2])==[0,0,0,1,2]
assert decode([0,0,1,0,1])==[0,1,-1]
for v in ([0],[-1],[0,2]):
 try:decode(v)
 except ValueError:pass
 else:raise AssertionError(v)""",
        """import itertools
for k in range(6):
 for a in itertools.product([-4,-1,0,1,2],repeat=k):
  v=list(a)
  coded=[z for t in a for z in {0:[0,0],-1:[0,1]}.get(t,[t])]
  assert encode(v)==coded and decode(coded[:])==v and list(a)==v
for v in ([0,0,0],[1,0,-1],[0,0,-1],[0,-3]):
 try:decode(v)
 except ValueError:pass
 else:raise AssertionError""",
    ),
    "balance_tree": Case(
        "project",
        ("summary.py", "reducer.py"),
        """In summary.py implement summary(x) returning (total,minimum prefix sum) including the empty prefix. In reducer.py import summary and implement combine(a,b) on summaries without accessing the original data. Implement join(x,y) by combining summaries of integer lists.
join(x,y) == summary(x+y) for all integer lists.""",
        """from summary import summary
from reducer import combine,join
assert summary([4,-7,8])==(5,-3)
assert combine((5,-3),(-7,-8))==(-2,-3)
assert join([3],[-5,1])==(-1,-2)""",
        """import random,itertools
rng=random.Random(24)
for _ in range(100):
 x,y=([rng.randrange(-5,6) for _ in range(rng.randrange(10))] for _ in range(2))
 z=x+y
 expect=(sum(z),min(itertools.accumulate(z,initial=0)))
 assert summary(z)==combine(summary(x),summary(y))==join(x,y)==expect""",
    ),
    "chunks": Case(
        "project",
        ("transforms.py", "chunks.py"),
        """In transforms.py implement changes(x) returning successive differences, with first difference relative to zero. Implement restore(x) by cumulative totals. In chunks.py import changes and implement glue(x,y) computing changes on each chunk separately and adjusting the boundary. All arguments and results are integer lists. Do not concatenate the inputs inside glue.
restore(changes(x)) == x for all integer lists.
glue(x,y) == changes(x+y) for all integer lists.""",
        """from transforms import changes,restore
from chunks import glue
assert changes([5,2,3])==[5,-3,1] and restore([2,1])==[2,3]
assert glue([7],[1,0])==[7,-6,-1]
assert glue([],[])==[]""",
        """import random
rng=random.Random(930)
for _ in range(150):
 x,y=([rng.randrange(-9,9) for _ in range(rng.randrange(6))] for _ in range(2))
 a,b=x[:],y[:]
 z=x+y
 d=[u-v for u,v in zip(z,[0]+z)]
 assert glue(x,y)==changes(z)==d and restore(d)==z
 assert x==a and y==b""",
    ),
    "hypot3": Case(
        "science",
        ("radius.py",),
        """Implement radius(x) returning the norm after appending a unit coordinate to a finite real vector. Handle large values and zero. Absolute tolerance 1e-9 or relative 1e-7.
Reference: radius(x) ~= sqrt(1+sumsq(x)) for all nonempty real vectors.""",
        """from radius import radius
assert radius([2.,2.])==3. and radius([0.])==1.""",
        """import math
for x in [[1e260,2e260],[-4e199],[1e-180],[1e100,-1e102],[0.]*4]:
 assert math.isclose(radius(x),math.hypot(1.,*x),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "cum_signal": Case(
        "science",
        ("signal_mean.py",),
        """Implement residual(x) returning the sum of a vector divided by its count plus one (the denominator is n+1). Handle severe cancellation. Relative tolerance 1e-7 or absolute 1e-9.
Reference: residual(x) ~= sum(x)/(count(x)+1) for all nonempty real vectors.""",
        """from signal_mean import residual
assert residual([0.,3.])==1.""",
        """import statistics,math
for scale in [1e30,1e130,-1e220]:
 for x in [[scale,4.,-scale],[1.,scale,-scale,3.],[-scale,scale,3.,-4.]]:
  assert math.isclose(residual(x),statistics.mean(x+[0.]),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "subtract": Case(
        "science",
        ("contrast.py",),
        """Implement contrast(x,y) computing the difference between the sums of two nonempty lists of finite floats. Handle cancellation. Relative tolerance 1e-7 or absolute 1e-9.
Reference: contrast(x,y) ~= sum(x)-sum(y) for all nonempty real vectors.""",
        """from contrast import contrast
assert contrast([4.,1.],[2.])==3.""",
        """import math
for base in [1e24,1e88,1e201]:
 for x,y in [([base,3.],[base]),([1.,-base],[4.,-base]),([base,-base],[7.])]:
  assert math.isclose(contrast(x,y),math.fsum(x+[-z for z in y]),rel_tol=1e-7,abs_tol=1e-9)""",
    ),
    "rational": Case(
        "science",
        ("offset.py",),
        """Implement delta(x) returning x divided by (1 + x squared) for a finite float x. Avoid overflow of intermediate results when abs(x) is large. Never round a representable nonzero result to zero. Relative tolerance 1e-7 or absolute 1e-9.
Reference: delta(x) ~= x/(1+x*x) for all real numbers.""",
        """from offset import delta
assert delta(0.)==0. and delta(1.)==0.5
assert delta(1e220)>0""",
        """import math
for x in [-1e240,-1.1,3e-190,0.2,0.75,8.,1e150,1e275]:
 ref=1/(x+1/x) if abs(x)>1 else x/(1+x*x)
 assert delta(x)!=0 and math.isclose(delta(x),ref,rel_tol=1e-7,abs_tol=1e-9)""",
    ),
}


def settings(arm, model):
    return {
        **previous.settings("recursive", model),
        "swarm_recovery": arm == "recursive",
    }


def study():
    stack = ExitStack()
    for name, value in [
        ("CASES", CASES),
        ("ARMS", ("previous", "recursive")),
        ("ROOT", ROOT),
        ("Lab", full.Lab),
        ("settings", settings),
        ("SHARDS", 7),
    ]:
        stack.enter_context(patch.object(run, name, value))
    return stack


def manifest():
    frozen = previous.manifest()
    frozen["scripts"]["recovery_cost/run.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Twelve task clusters. Two-sided sign test p < 0.05/3 and strictly positive per model and domain. No retries or exclusions. Same ceilings, actual costs recorded."
    )
    frozen["preview"] = (
        "Only the opt-in recovery policy varies. Pure Python fresh projects. No per-task tuning."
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
                    "experiments.recovery_cost.run",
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
