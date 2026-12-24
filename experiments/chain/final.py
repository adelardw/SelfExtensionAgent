"""Final untouched cases after the pre-emptive reconstruction change."""

import asyncio
import sys
from pathlib import Path

from experiments.control.tasks import case

from .run import HERE, base, manifest

CASES = {
    "telemetry": case(
        "Repair signed integer time series. Do not mutate inputs. "
        "bucket.py bucket(t,w) returns the start of the half-open width w integer bucket containing t. "
        "Buckets are aligned to 0 and w is positive. groupbytime.py groupbytime(rows) returns a "
        "dictionary from bucket id to list of readings in input order given a list of (id,reading) pairs. "
        "midpoint.py midpoint(xs) returns the median rounded DOWN on a nonempty list of integers. "
        "rollup.py rollup(rows,w) must compose all three helpers to return a list of (bucket start,"
        " rounded median) sorted by start given a list of (time,reading) pairs. Preserve imports and signatures.\n"
        "midpoint is permutation invariant.",
        {
            "bucket": (
                """def bucket(t,w):
    return (t//w)*w
""",
                "t//w",
                "int(t/w)",
                ["bucket(-1,5) == -5", "bucket(-7,4) == -8", "bucket(8,4) == 8"],
            ),
            "groupbytime": (
                """def groupbytime(rows):
    out={}
    for k,v in rows:
        out.setdefault(k,[]).append(v)
    return out
""",
                "append(v)",
                "insert(0,v)",
                [
                    "groupbytime([(0,2),(0,1)]) == {0:[2,1]}",
                    "groupbytime([(-1,2),(1,0),(-1,3)]) == {-1:[2,3],1:[0]}",
                    "groupbytime([]) == {}",
                ],
            ),
            "midpoint": (
                """def midpoint(xs):
    a=sorted(xs)
    n=len(a)
    return (a[(n-1)//2]+a[n//2])//2
""",
                "(n-1)//2",
                "n//2",
                [
                    "midpoint([4,-3]) == 0",
                    "midpoint([-4,-3,-5,8]) == -4",
                    "midpoint([2,5,0]) == 2",
                ],
            ),
            "rollup": (
                """from bucket import bucket
from groupbytime import groupbytime
from midpoint import midpoint
def rollup(rows,w):
    d=groupbytime([(bucket(t,w),v) for t,v in rows])
    return [(k,midpoint(d[k])) for k in sorted(d)]
""",
                "sorted(d)",
                "d",
                [
                    "rollup([(3,4),(1,5)],2) == [(0,5),(2,4)]",
                    "rollup([(0,1),(-1,2),(1,0)],3) == [(-3,2),(0,0)]",
                    "rollup([],4) == []",
                ],
            ),
        },
        """from rollup import rollup
from midpoint import midpoint
from groupbytime import groupbytime
from bucket import bucket
from random import Random
from statistics import median
from math import floor
r=Random(69239)
for i in range(240):
    rows=[(r.randrange(-12,13),r.randrange(-40,41)) for _ in range(r.randrange(20))]
    w=r.randrange(1,12)
    indices={t-t%w for t,_ in rows}
    groups={k:[v for t,v in rows if k<=t<k+w] for k in indices}
    assert groupbytime([(t-t%w,v) for t,v in rows])==groups
    assert all(bucket(t,w)==t-t%w for t,_ in rows)
    assert all(midpoint(a.copy())==floor(median(a)) for a in groups.values())
    x=rows.copy()
    assert rollup(x,w)==[(k,floor(median(groups[k]))) for k in sorted(groups)] and x==rows
""",
    ),
    "filters": case(
        "Repair binary morphology of lists of booleans. Do not mutate inputs. "
        "runs.py runs(xs) returns sorted half-open index pairs for maximal True runs, as a list of tuples. "
        "glue.py glue(spans,gap) merges consecutive half-open runs separated by at most gap False entries, "
        "transitively, returning a list of tuples. Input is a sorted list of disjoint nonempty runs. "
        "paint.py paint(spans,n) returns a length n list of booleans with the given half-open runs set True. "
        "clean.py clean(xs,gap,width) must use all three helpers to first glue then remove runs shorter "
        "than width and return the resulting list of booleans. gap is nonnegative, width positive. "
        "All spans are within bounds. Preserve signatures and imports.",
        {
            "runs": (
                """def runs(xs):
    out=[]
    start=None
    for i,x in enumerate(xs+[False]):
        if start is None and x:
            start=i
        elif start is not None and not x:
            out.append((start,i))
            start=None
    return out
""",
                "xs+[False]",
                "xs",
                [
                    "runs([True]) == [(0,1)]",
                    "runs([True,False,True]) == [(0,1),(2,3)]",
                    "runs([]) == []",
                ],
            ),
            "glue": (
                """def glue(spans,gap):
    out=[]
    for a,b in spans:
        if out and a-out[-1][1]<=gap:
            out[-1]=(out[-1][0],b)
        else:
            out.append((a,b))
    return out
""",
                "<=gap",
                "<gap",
                [
                    "glue([(0,1),(3,4)],2) == [(0,4)]",
                    "glue([],0) == []",
                    "glue([(0,1),(2,3),(4,5)],1) == [(0,5)]",
                ],
            ),
            "paint": (
                """def paint(spans,n):
    out=[False]*n
    for a,b in spans:
        for i in range(a,b):
            out[i]=True
    return out
""",
                "range(a,b)",
                "range(a,b-1)",
                [
                    "paint([(0,1)],2) == [True,False]",
                    "paint([(1,3)],3) == [False,True,True]",
                    "paint([],0) == []",
                ],
            ),
            "clean": (
                """from runs import runs
from glue import glue
from paint import paint
def clean(xs,gap,width):
    merged=glue(runs(xs),gap)
    return paint([(a,b) for a,b in merged if b-a>=width],len(xs))
""",
                "b-a>=width",
                "b-a>width",
                [
                    "clean([True],0,1) == [True]",
                    "clean([True,False,True],1,3) == [True,True,True]",
                    "clean([],4,2) == []",
                ],
            ),
        },
        """from runs import runs
from glue import glue
from paint import paint
from clean import clean
from itertools import product,groupby
def spans(a):
    p=0
    out=[]
    for x,g in groupby(a):
        k=len(list(g))
        if x: out.append((p,p+k))
        p+=k
    return out
for n in range(8):
    for x in product((False,True),repeat=n):
        a=list(x)
        assert runs(a)==spans(x) and paint(spans(x),n)==a
        for g in (0,1,3):
            b=a.copy()
            for l,r in spans([not v for v in x]):
                if l and r<n and r-l<=g: b[l:r]=[True]*(r-l)
            assert glue(spans(x),g)==spans(b)
            for w in (1,2,4):
                expected=[any(l<=i<r and r-l>=w for l,r in spans(b)) for i in range(n)]
                assert clean(a,g,w)==expected and a==list(x)
""",
    ),
}


def spec():
    m = manifest()
    m["driver"] = base.fingerprint(Path(__file__).read_text())
    m["protocol"] += (
        " Final test after reserving a reconstruction call. Both cases new."
    )
    return m


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.CASES = CASES
    base.ROOT = HERE / "final"
    base.manifest = spec
    asyncio.run(base.main(sys.argv[1:]))
