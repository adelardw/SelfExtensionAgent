"""Frozen transfer after developing the recovery gate. Two new workloads."""

import asyncio
import sys
from pathlib import Path

from experiments.control.tasks import case

from .run import HERE, base, manifest

CASES = {
    "sequencer": case(
        "Repair the replay of events split across overlapping pages. All records are pairs "
        "(integer id, integer value). Do not mutate inputs. coindex.py coindex(pages) returns "
        "a dictionary from id to its LAST seen value across a list of lists of records. "
        "islands.py islands(ids) groups a list of distinct integer ids into sorted consecutive "
        "runs, returning a list of inclusive (lo,hi) tuples in increasing order. "
        "deltas.py deltas(values) returns first value followed by adjacent differences in "
        "input order, or [] if empty. replay.py replay(pages) must use all three helpers "
        "to return a sorted list of (lo,hi,list of deltas of final values in increasing id "
        "order), resetting deltas per run. Preserve imports and signatures.\n"
        "islands is permutation invariant.",
        {
            "coindex": (
                """def coindex(pages):
    out={}
    for page in pages:
        for i,v in page:
            out[i]=v
    return out
""",
                "out[i]=v",
                "out.setdefault(i,v)",
                [
                    "coindex([[(2,1)],[(2,0)]]) == {2:0}",
                    "coindex([[],[(0,1),(0,2)]]) == {0:2}",
                    "coindex([]) == {}",
                ],
            ),
            "islands": (
                """def islands(ids):
    out=[]
    for i in sorted(ids):
        if out and out[-1][1]+1==i:
            out[-1]=(out[-1][0],i)
        else:
            out.append((i,i))
    return out
""",
                "out[-1][1]+1",
                "out[-1][0]+1",
                [
                    "islands([-1,1,0]) == [(-1,1)]",
                    "islands([1,2,4,5,6]) == [(1,2),(4,6)]",
                    "islands([]) == []",
                ],
            ),
            "deltas": (
                """def deltas(values):
    out=[]
    last=0
    for v in values:
        out.append(v-last)
        last=v
    return out
""",
                "last=v",
                "last=v-last",
                [
                    "deltas([1,3,7]) == [1,2,4]",
                    "deltas([2]) == [2]",
                    "deltas([-2,0,-1]) == [-2,2,-1]",
                ],
            ),
            "replay": (
                """from coindex import coindex
from islands import islands
from deltas import deltas
def replay(pages):
    index=coindex(pages)
    out=[]
    for lo,hi in islands(list(index)):
        out.append((lo,hi,deltas([index[k] for k in range(lo,hi+1)])))
    return out
""",
                "range(lo,hi+1)",
                "range(lo,hi)",
                [
                    "replay([[(3,8),(2,2)]]) == [(2,3,[2,6])]",
                    "replay([[(0,0)],[(2,2)]]) == [(0,0,[0]),(2,2,[2])]",
                    "replay([]) == []",
                ],
            ),
        },
        """from replay import replay
from coindex import coindex
from islands import islands
from deltas import deltas
from random import Random
from itertools import groupby, accumulate
from copy import deepcopy
rng=Random(47113)
for _ in range(250):
    pages=[[(rng.randrange(-9,10),rng.randrange(-20,21)) for _ in range(rng.randrange(9))] for _ in range(rng.randrange(8))]
    saved=deepcopy(pages)
    d=dict(record for page in pages for record in page)
    assert coindex(pages)==d
    spans=[]
    for key,g in groupby(enumerate(sorted(d)),lambda t:t[1]-t[0]):
        ids=[t[1] for t in g]
        spans.append((ids[0],ids[-1]))
    assert islands(list(d))==spans
    assert list(accumulate(deltas(list(d.values()))))==list(d.values())
    result=replay(pages)
    assert pages==saved and [(a,b) for a,b,v in result]==spans
    for a,b,v in result:
        assert list(accumulate(v))==[d[i] for i in range(a,b+1)]
""",
    ),
    "retrieval": case(
        "Repair evaluation of ranked recommendations. Input lists contain integer ids, "
        "possibly repeated. Do not mutate inputs. uniqueids.py uniqueids(xs) returns the "
        "list of distinct ids in order of FIRST appearance. matches.py matches(ranked,truth) "
        "returns a list of booleans for membership of each ranked item in truth. "
        "precision.py precision(flags) returns a list of cumulative precision at every "
        "one-based rank, given a list of boolean hits. averagep.py averagep(predicted,truth,k) "
        "must use all three helpers to compute average precision at k. Deduplicate both lists "
        "first. Use top k unique predictions, sum precision only at hit ranks, divide by the "
        "smaller of k and distinct truth count. Return 0.0 if denominator is zero. "
        "k is a nonnegative integer. Preserve imports and signatures.",
        {
            "uniqueids": (
                """def uniqueids(xs):
    seen=set()
    out=[]
    for v in xs:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out
""",
                "out.append(v)",
                "out.insert(0,v)",
                [
                    "uniqueids([0,2,0,1]) == [0,2,1]",
                    "uniqueids([-1,0]) == [-1,0]",
                    "uniqueids([]) == []",
                ],
            ),
            "matches": (
                """def matches(ranked,truth):
    keys=set(truth)
    return [v in keys for v in ranked]
""",
                "v in keys",
                "v not in keys",
                [
                    "matches([3,3,2],[3]) == [True,True,False]",
                    "matches([0],[]) == [False]",
                    "matches([],[-2]) == []",
                ],
            ),
            "precision": (
                """def precision(flags):
    out=[]
    n=0
    for i,v in enumerate(flags,1):
        n+=v
        out.append(n/i)
    return out
""",
                "n/i",
                "n/len(flags)",
                [
                    "precision([True,False]) == [1.,0.5]",
                    "precision([True,True,True]) == [1.,1.,1.]",
                    "precision([]) == []",
                ],
            ),
            "averagep": (
                """from uniqueids import uniqueids
from matches import matches
from precision import precision
def averagep(predicted,truth,k):
    targets=uniqueids(truth)
    denom=min(k,len(targets))
    flags=matches(uniqueids(predicted)[:k],targets)
    return sum(p for p,v in zip(precision(flags),flags) if v)/denom if denom else 0.0
""",
                "min(k,len(targets))",
                "len(targets)",
                [
                    "averagep([1],[1,2],1) == 1.",
                    "averagep([3,3,2],[2,1,4],2) == 0.25",
                    "averagep([],[],1) == 0.",
                ],
            ),
        },
        """from random import Random
from averagep import averagep
from uniqueids import uniqueids
from matches import matches
from precision import precision
r=Random(4891)
for _ in range(450):
    p=[r.randrange(-2,6) for _ in range(r.randrange(10))]
    t=[r.randrange(-2,6) for _ in range(r.randrange(8))]
    ranked=list(dict.fromkeys(p))
    assert uniqueids(p.copy())==ranked
    hits=[v in t for v in p]
    assert matches(p.copy(),t.copy())==hits
    assert precision(hits.copy())==[sum(hits[:i])/i for i in range(1,len(hits)+1)]
    for k in (0,1,3,6,14):
        ranks=[i+1 for i,v in enumerate(ranked[:k]) if v in t]
        expected=sum((j+1)/i for j,i in enumerate(ranks))/max(1,min(k,len(set(t))))
        a,b=p.copy(),t.copy()
        assert abs(averagep(a,b,k)-expected)<1e-10 and a==p and b==t
""",
    ),
}


def spec():
    m = manifest()
    m["driver"] = base.fingerprint(Path(__file__).read_text())
    m["protocol"] += (
        " New tasks after recovery change. Same caps and no runtime tuning."
    )
    return m


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.CASES = CASES
    base.ROOT = HERE / "transfer"
    base.manifest = spec
    asyncio.run(base.main(sys.argv[1:]))
