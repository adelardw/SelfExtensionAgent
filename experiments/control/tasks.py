"""Two synthetic integration tasks. Public assertions never include the hidden oracle."""


def case(task, parts, hidden):
    modules, oracle, seeds = {}, {}, {}
    for name, (src, old, new, assertions) in parts.items():
        assert src.count(old) == 1
        modules[name] = [
            f"from {name} import {name}\nassert {expr}" for expr in assertions
        ]
        oracle[name] = src
        seeds[name] = src.replace(old, new)
    return {
        "task": task,
        "modules": modules,
        "seeds": seeds,
        "oracle": oracle,
        "hidden": hidden,
    }


CASES = {
    "calendar": case(
        "Repair integer half-open time ranges. Inputs are lists of integer pairs with start <= end. "
        "Never mutate inputs. clip.py clip(rows,lo,hi) intersects each interval with [lo,hi), "
        "discarding empties and preserving order. merge.py merge(rows) returns sorted disjoint "
        "nonempty intervals, coalescing overlaps and touching endpoints. gaps.py gaps(rows,lo,hi) "
        "returns all nonempty free intervals in [lo,hi) given sorted nonempty disjoint busy "
        "intervals inside that window. All three return lists of tuples. lo <= hi. "
        "slots.py slots(rows,lo,hi,width) must use all three helpers to return a sorted list "
        "of integer start times for every free window of positive integer length width, including "
        "overlapping possibilities. Preserve signatures and imports.",
        {
            "clip": (
                """def clip(rows,lo,hi):
    return [(max(a,lo),min(b,hi)) for a,b in rows if max(a,lo)<min(b,hi)]
""",
                "max(a,lo)<min",
                "max(a,lo)<=min",
                [
                    "clip([(1,3)],3,5) == []",
                    "clip([(0,2),(4,4)],1,6) == [(1,2)]",
                    "clip([],1,2) == []",
                ],
            ),
            "merge": (
                """def merge(rows):
    out=[]
    for a,b in sorted(rows):
        if a==b: continue
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(out[-1][1],b))
        else:
            out.append((a,b))
    return out
""",
                "a<=out",
                "a>=out",
                [
                    "merge([(1,2),(4,6)]) == [(1,2),(4,6)]",
                    "merge([(0,4),(1,3),(4,7)]) == [(0,7)]",
                    "merge([]) == []",
                ],
            ),
            "gaps": (
                """def gaps(rows,lo,hi):
    out=[]
    for a,b in rows:
        if lo<a: out.append((lo,a))
        lo=b
    if lo<hi: out.append((lo,hi))
    return out
""",
                "if lo<hi",
                "if lo>hi",
                [
                    "gaps([],0,5) == [(0,5)]",
                    "gaps([(2,4)],0,5) == [(0,2),(4,5)]",
                    "gaps([],1,1) == []",
                ],
            ),
            "slots": (
                """from clip import clip
from merge import merge
from gaps import gaps
def slots(rows,lo,hi,width):
    free=gaps(merge(clip(rows,lo,hi)),lo,hi)
    return [t for a,b in free for t in range(a,b-width+1)]
""",
                "b-width+1",
                "b-width",
                [
                    "slots([],0,3,3) == [0]",
                    "slots([(1,3)],0,6,2) == [3,4]",
                    "slots([(0,9)],0,5,1) == []",
                ],
            ),
        },
        """from random import Random
from slots import slots
from clip import clip
from merge import merge
from gaps import gaps
rng=Random(6921)
def spans(cells):
    starts=sorted(x for x in cells if x-1 not in cells)
    ends=sorted(x+1 for x in cells if x+1 not in cells)
    return list(zip(starts,ends))
for _ in range(300):
    lo,hi=sorted(rng.choices(range(-6,8),k=2))
    rows=[tuple(sorted(rng.choices(range(-9,10),k=2))) for _ in range(rng.randrange(10))]
    cells=[set(range(a,b)) for a,b in rows]
    busy=set().union(*cells)
    frame=set(range(lo,hi))
    free=frame-busy
    assert clip(rows.copy(),lo,hi)==[p for cell in cells for p in spans(cell & frame)]
    assert merge(rows.copy())==spans(busy)
    assert gaps(spans(frame & busy),lo,hi)==spans(free)
    for w in [1,2,5]:
        inp=rows.copy()
        assert slots(inp,lo,hi,w)==sorted(t for t in free if set(range(t,t+w))<=free)
        assert rows==inp
""",
    ),
    "ranking": case(
        "Repair a binary classifier threshold evaluator. rows is a list of (integer score, "
        "integer label 0 or 1) pairs. No input mutation. thresholds.py thresholds(rows) returns "
        "the list of distinct observed scores in descending order. counts.py counts(rows,t) returns "
        "(TP,FP,FN) as a tuple when positive means score >= t. ratio.py ratio(tp,fp,fn) returns "
        "the F1 score, or 0.0 for a zero denominator. choosecut.py choosecut(rows) must use all three "
        "helpers to return the observed threshold with highest F1, breaking ties in favor of the "
        "highest threshold. Return None for empty rows. Preserve imports and signatures.",
        {
            "thresholds": (
                """def thresholds(rows):
    return sorted({x for x,y in rows}, reverse=True)
""",
                "reverse=True",
                "reverse=False",
                [
                    "thresholds([(1,0),(2,1)]) == [2,1]",
                    "thresholds([(-1,1),(3,0),(3,1)]) == [3,-1]",
                    "thresholds([]) == []",
                ],
            ),
            "counts": (
                """def counts(rows,t):
    tp=fp=fn=0
    for s,y in rows:
        if s>=t:
            tp+=y
            fp+=1-y
        else:
            fn+=y
    return tp,fp,fn
""",
                "s>=t",
                "s>t",
                [
                    "counts([(2,1)],2) == (1,0,0)",
                    "counts([(0,0),(-1,1)],0) == (0,1,1)",
                    "counts([],5) == (0,0,0)",
                ],
            ),
            "ratio": (
                """def ratio(tp,fp,fn):
    d=2*tp+fp+fn
    return 2*tp/d if d else 0.0
""",
                "2*tp+fp+fn",
                "tp+fp+fn",
                ["ratio(1,0,0) == 1.0", "ratio(2,1,1) == 2/3", "ratio(0,0,0) == 0.0"],
            ),
            "choosecut": (
                """from thresholds import thresholds
from counts import counts
from ratio import ratio
def choosecut(rows):
    best,value=None,-1
    for t in thresholds(rows):
        score=ratio(*counts(rows,t))
        if score>value:
            best,value=t,score
    return best
""",
                "score>value",
                "score>=value",
                [
                    "choosecut([(2,0),(1,0)]) == 2",
                    "choosecut([(0,0),(-2,0)]) == 0",
                    "choosecut([]) is None",
                ],
            ),
        },
        """from random import Random
from fractions import Fraction
from thresholds import thresholds
from counts import counts
from ratio import ratio
from choosecut import choosecut
rng=Random(7301)
for _ in range(300):
    rows=[(rng.randrange(-5,6),rng.randrange(2)) for _ in range(rng.randrange(24))]
    actual={i for i,(_,y) in enumerate(rows) if y}
    ts=[t for t in range(5,-6,-1) if any(s==t for s,y in rows)]
    assert thresholds(rows.copy())==ts
    options=[]
    for t in range(-6,7):
        predicted={i for i,(s,_) in enumerate(rows) if s>=t}
        denom=len(actual)+len(predicted)
        score=Fraction(2*len(actual&predicted),denom or 1)
        args=len(actual&predicted),len(predicted-actual),len(actual-predicted)
        assert counts(rows.copy(),t)==args
        assert abs(ratio(*args)-float(score))<1e-12
        if t in ts: options.append((score,t))
    inp=rows.copy()
    assert choosecut(inp)==max(options,default=(None,None))[1]
    assert inp==rows
""",
    ),
}
