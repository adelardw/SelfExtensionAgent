"""Exploratory trial. Freeze the candidate policy, hidden graders and assignments together."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.project_information import full, run, transfer
from experiments.project_information.tasks import Case

ROOT = Path(__file__).parent.resolve() / "runs"
SHARDS = run.SHARDS
CASES = {
    "discord": Case(
        "algorithms",
        ("discord.py",),
        """Implement discord(x) in O(n log n), counting index pairs i < j where x[i] > x[j]. Also implement pairs(x) by enumeration. The input is an integer list.
discord(x) returns the number of inversions for all integer lists.
discord(x) == pairs(x) for all integer lists.""",
        """from discord import discord,pairs
assert discord([4,1,3])==pairs([4,1,3])==2""",
        """import itertools
for k in range(7):
 for a in itertools.product([-2,0,1],repeat=k):
  v=list(a)
  assert discord(v)==pairs(v)==sum(x>y for x,y in itertools.combinations(a,2))
  assert v==list(a)
assert discord(list(range(12000,0,-1)))==71994000""",
    ),
    "balanced": Case(
        "algorithms",
        ("balanced.py",),
        """Implement linear(x) in O(n) and slow(x) by enumerating intervals. Return the number of nonempty contiguous subarrays whose count of strictly positive elements equals the count of strictly negative elements. Zero is neither sign. x is a list of integers.
linear(x) == slow(x) for all integer lists.""",
        """from balanced import linear,slow
assert linear([1,-3,1])==slow([1,-3,1])==2""",
        """import itertools
for k in range(7):
 for a in itertools.product([-7,0,5],repeat=k):
  v=list(a)
  expected=sum(b.count(-7)==b.count(5) for i in range(k) for j in range(i+1,k+1) for b in [a[i:j]])
  assert linear(v)==slow(v)==expected and v==list(a)
assert linear([0]*10000)==50005000""",
    ),
    "stitch": Case(
        "project",
        ("sequence.py", "stream.py"),
        """In sequence.py implement batch(x) by dynamic programming. In stream.py implement a class Length with push(value) updating and returning the current longest strictly increasing subsequence length in O(log n) per insertion. Also implement feed(x) using that class. Return 0 for an empty list.
batch(x) returns the longest strictly increasing subsequence length for all integer lists.
batch(x) == feed(x) for all integer lists.""",
        """from sequence import batch
from stream import Length,feed
assert batch([2,1,3])==feed([2,1,3])==2 and Length().push(3)==1""",
        """import itertools
for k in range(6):
 for a in itertools.product([-6,0,4],repeat=k):
  acc=Length()
  for i,t in enumerate(a,1):
   b=a[:i]
   truth=max(len(v) for j in range(i+1) for v in itertools.combinations(b,j) if list(v)==sorted(set(v)))
   assert acc.push(t)==feed(list(b))==batch(list(b))==truth
assert feed([])==batch([])==0
assert feed(list(range(15000)))==15000""",
    ),
    "ranges": Case(
        "project",
        ("blocks.py", "span.py"),
        """In blocks.py implement blocks(x) returning sorted inclusive runs of consecutive integers as a list of (low,high) tuples over all distinct input values. In span.py import blocks and implement largest(x) returning the longest such run's length, 0 if empty. Also in span.py implement scan(x) independently in expected linear time using a set.
largest(x) == scan(x) for all integer lists.""",
        """from blocks import blocks
from span import largest,scan
assert largest([4,2,3,7])==scan([4,2,3,7])==3
assert blocks([3,5])==[(3,3),(5,5)]""",
        """import random
rng=random.Random(490)
for _ in range(80):
 v=[rng.randrange(-9,9) for _ in range(rng.randrange(24))]
 runs=[]
 for t in range(-9,9):
  if t not in v:continue
  if t-1 in v:runs[-1]=(runs[-1][0],t)
  else:runs.append((t,t))
 assert blocks(v[:])==runs
 assert largest(v[:])==scan(v[:])==max([0]+[b-a+1 for a,b in runs])
assert scan([10**12,-10**12])==1""",
    ),
    "energy": Case(
        "science",
        ("energy.py",),
        """Implement amplitude(x) on nonempty lists of finite floats. Handle very large and very small magnitudes without overflowing or prematurely underflowing. Use relative tolerance 1e-7 or absolute tolerance 1e-9.
amplitude(x) returns the root mean square for all nonempty real vectors.""",
        """from energy import amplitude
assert abs(amplitude([0.,-2.,0.,0.])-1.)<1e-10""",
        """import math
for e in [-240,-80,0,80,170,235]:
 for a in ([2.,-3.,5.],[0.],[-4.],[1.,0.,0.,0.,1.]):
  v=[t*10.**e for t in a]
  assert math.isclose(amplitude(v), math.hypot(*v)/math.sqrt(len(v)), rel_tol=1e-7, abs_tol=1e-9)""",
    ),
    "average": Case(
        "science",
        ("aggregate.py",),
        """Implement union_mean(x,y) for the combined samples of two nonempty lists of finite floats. Avoid cancellation on opposite large values. Absolute tolerance 1e-9 or relative 1e-7.
Reference: union_mean(x,y) ~= mean(x+y) for all nonempty real vectors.""",
        """from aggregate import union_mean
assert union_mean([1.,2.],[6.])==3.""",
        """import math,statistics
for a in [2.**64,1e95,-1e150,0.]:
 for x,y in [([a,4.],[-a]),([1.,a,-a],[2.,-3.,0.5]),([a],[-a,0.125,-0.25])]:
  assert math.isclose(union_mean(x,y),statistics.mean(x+y),abs_tol=1e-9,rel_tol=1e-7)""",
    ),
}


def settings(arm, model):
    # Both recursive arms use the prior project verification policy and same reserve.
    base = transfer.settings("recursive" if arm == "previous" else arm, model)
    return {**base, "swarm_references": arm == "recursive"}


def manifest():
    frozen = transfer.manifest()
    frozen["scripts"]["independent_references/run.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["preview"] = (
        "Six new tasks, same full adapter, no pooling or retries. Previous includes project relations. Recursive adds references."
    )
    return frozen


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
                    "experiments.independent_references.run",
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
