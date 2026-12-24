"""Fresh paired transfer study of the integrated reference policy."""

import asyncio
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import run as first
from .run import Case, run

ROOT = first.ROOT.parent / "transfer_runs"
CASES = {
    "nonzero": Case(
        "algorithms",
        ("parts.py",),
        """Implement parts(x) in O(n) and brute(x) by enumerating intervals. Return the number of nonempty contiguous subarrays whose sum is divisible by 4, for a list of integers.
parts(x) == brute(x) for all integer lists.""",
        """from parts import parts,brute
assert parts([2,2,1])==brute([2,2,1])==1""",
        """import itertools
for k in range(7):
 for a in itertools.product([-2,0,3],repeat=k):
  v=list(a)
  assert parts(v)==brute(v)==sum(sum(v[i:j])%4==0 for i in range(k) for j in range(i+1,k+1))
  assert v==list(a)
assert parts([4]*30000)==450015000""",
    ),
    "gaps": Case(
        "algorithms",
        ("gaps.py",),
        """Implement missing(x) and scan(x) returning the smallest positive integer absent from x. missing must run in O(n) time with constant auxiliary space besides a single shallow copy. Implement scan independently by sorting. x is an integer list.
missing(x) == scan(x) for all integer lists.""",
        """from gaps import missing,scan
assert missing([2,1,5])==scan([2,1,5])==3""",
        """import itertools
for k in range(6):
 for a in itertools.product([-1,0,1,2,4],repeat=k):
  v=list(a)
  assert missing(v)==scan(v)==next(t for t in range(1,k+2) if t not in a)
  assert v==list(a)
assert missing(list(range(30000,0,-1)))==30001""",
    ),
    "pal": Case(
        "algorithms",
        ("pal.py",),
        """Implement cuts(x) and simple(x) returning the minimum number of deletions required to turn an integer list into a palindrome. Use O(n^2) time for cuts. Implement simple by enumerating subsequences.
cuts(x) == simple(x) for all integer lists.""",
        """from pal import cuts,simple
assert cuts([1,2,3,1])==simple([1,2,3,1])==1""",
        """import itertools
for k in range(7):
 for a in itertools.product([-1,0,4],repeat=k):
  v=list(a)
  expected=k-max(j for j in range(k+1) if any(b==b[::-1] for b in itertools.combinations(a,j)))
  assert cuts(v)==simple(v)==expected and v==list(a)
assert cuts(list(range(120)))==119""",
    ),
    "runs": Case(
        "project",
        ("encoder.py", "lookup.py"),
        """In encoder.py implement runs(x) returning (value, count) tuples in a list for consecutive equal integers. In lookup.py import runs and implement longest(x) returning the largest count, zero when empty. Also implement direct(x) in one pass without storing all groups.
longest(x) == direct(x) for all integer lists.""",
        """from encoder import runs
from lookup import longest,direct
assert longest([2,2,7])==direct([2,2,7])==2
assert runs([2])==[(2,1)]""",
        """import itertools
for k in range(7):
 for a in itertools.product([-1,0,4], repeat=k):
  v=list(a)
  groups=[(key,len(list(g))) for key,g in itertools.groupby(a)]
  assert runs(v)==groups
  assert longest(v)==direct(v)==max([0]+[z for _,z in groups])
  assert v==list(a)""",
    ),
    "middles": Case(
        "project",
        ("batch.py", "stream.py"),
        """Implement center(x) in batch.py using sorting and online(x) in stream.py using a running median class Tracker with method push(value) returning the updated median after each insertion in O(log n). For even length use the arithmetic mean of both middle elements.
center(x) returns the median for all nonempty integer lists.
center(x) == online(x) for all nonempty integer lists.""",
        """from batch import center
from stream import online,Tracker
assert center([2,3,1])==online([2,3,1])==2 and Tracker().push(3)==3""",
        """import random,statistics
rng=random.Random(920)
for _ in range(32):
 s=Tracker()
 a=[]
 for i in range(45):
  a.append(rng.randint(-6,6))
  assert s.push(a[-1])==online(a[:])==center(a[:])==statistics.median(a)""",
    ),
    "diagonal": Case(
        "science",
        ("bilinear.py",),
        """Implement bilinear(x,y) for the scalar product of two equal-length nonempty lists of finite floats with representable products. Preserve small residuals through cancellation. Relative tolerance 1e-7 or absolute 1e-9.
Reference: bilinear(x,y) ~= dot(x,y) for all nonempty real vectors.""",
        """from bilinear import bilinear
assert bilinear([1.,2.],[3.,-4.])==-5.""",
        """from fractions import Fraction
import math
for big in [1e30,-1e120,2.**78]:
 for a,b in [([big,1.,big],[2.,-3.,-2.]),([0.125,-big,big],[4.,0.5,0.5]),([3.,4.],[1.,2.])]:
  ref=sum(Fraction(i)*Fraction(j) for i,j in zip(a,b))
  assert math.isclose(bilinear(a,b),float(ref),abs_tol=1e-9,rel_tol=1e-7)""",
    ),
    "dispersion": Case(
        "science",
        ("scatter.py",),
        """Implement scatter(x) for nonempty samples of finite floats. Handle large offsets and avoid overflow when the result is representable. Relative tolerance 1e-7 or absolute 1e-9.
scatter(x) returns the population standard deviation for all nonempty real vectors.""",
        """from scatter import scatter
assert scatter([1.,3.])==1.""",
        """import math,statistics
for a in [[1e260,-1e260,0.],[1e160]*3,[1e12+i/32 for i in range(9)],[0.],[-5.,-1.,-2.,8.]]:
 assert math.isclose(scatter(a),statistics.pstdev(a),abs_tol=1e-9,rel_tol=1e-7)""",
    ),
    "soft": Case(
        "science",
        ("soft.py",),
        """Implement excess(x) computing the natural logarithm of the hyperbolic cosine of x. Use the mathematical definition and avoid overflow for any finite real x. Relative tolerance 1e-7 or absolute 1e-9.
Reference: excess(x) ~= ln((exp(x)+exp(-x))/2) for all real numbers.""",
        """from soft import excess
assert abs(excess(0.))<1e-12""",
        """import math
for u in [1.25,1e-6,9.,61.,900.,2048.,1e12]:
 for x in [u,-u]:
  assert math.isclose(excess(x),u+math.log1p(math.exp(-2*u))-math.log(2.),abs_tol=1e-9,rel_tol=1e-7)""",
    ),
}


def study():
    stack = ExitStack()
    for module, name, val in [
        (first, "CASES", CASES),
        (first, "ROOT", ROOT),
        (run, "ARMS", ("previous", "recursive")),
    ]:
        stack.enter_context(patch.object(module, name, val))
    stack.enter_context(first.study())
    return stack


base_manifest = first.manifest


def manifest():
    frozen = base_manifest()
    frozen["scripts"]["independent_references/transfer.py"] = run.core.fingerprint(
        Path(__file__).read_text()
    )
    frozen["criterion"] = (
        "Exploratory paired transfer, 8 new tasks. Positive in every domain and on every model, two-sided sign test by task p < 0.05/3 as in pilot. No pooling."
    )
    frozen["preview"] = (
        "One locked comparison of project relations vs references with joint inputs and recovery."
    )
    return frozen


async def main():
    args = first.sys.argv[1:]
    with study(), patch.object(first, "manifest", manifest):
        if args == ["live", "--live"]:

            async def shard(index):
                proc = await asyncio.create_subprocess_exec(
                    first.sys.executable,
                    "-m",
                    "experiments.independent_references.transfer",
                    str(index),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(run.SHARDS)))):
                raise ValueError("incomplete shard")
        else:
            await first.main()


if __name__ == "__main__":
    asyncio.run(main())
