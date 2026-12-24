"""Frozen post-development transfer. No updates to the runtime after seeing these scores."""

import asyncio
import sys
from pathlib import Path

from .run import HERE, base, manifest
from .tasks import case

CASES = {
    "framing": case(
        "Repair a stream codec. All inputs are lists of integers in 0..255. Do not mutate inputs. "
        "stuff.py stuff(data) returns a list replacing each 126 or 125 with the pair 125 followed "
        "by that integer XOR 32, leaving other values intact. unstuff.py unstuff(data) is the inverse "
        "for valid stuffed input. pieces.py pieces(stream) returns the list of sublists strictly "
        "between each two successive 126 delimiters. Preserve empty frames. Ignore any prefix before "
        "the first delimiter and suffix after the last. recover.py recover(stream) must use all three "
        "helpers to decode each piece, confirm it re-encodes exactly and return decoded lists in order. "
        "All frames are valid. Preserve imports and signatures.",
        {
            "stuff": (
                """def stuff(data):
    out=[]
    for n in data:
        if n in (125,126):
            out.extend((125,n^32))
        else:
            out.append(n)
    return out
""",
                "n^32",
                "n+32",
                [
                    "stuff([125]) == [125,93]",
                    "stuff([0,126,126]) == [0,125,94,125,94]",
                    "stuff([0,255]) == [0,255]",
                ],
            ),
            "unstuff": (
                """def unstuff(data):
    it=iter(data)
    return [next(it)^32 if n==125 else n for n in it]
""",
                "next(it)^32",
                "next(it)",
                [
                    "unstuff([125,94]) == [126]",
                    "unstuff([125,93,0,125,94]) == [125,0,126]",
                    "unstuff([93,94]) == [93,94]",
                ],
            ),
            "pieces": (
                """def pieces(stream):
    idx=[i for i,n in enumerate(stream) if n==126]
    return [stream[i+1:j] for i,j in zip(idx,idx[1:])]
""",
                "i+1:j",
                "i:j",
                [
                    "pieces([126,126]) == [[]]",
                    "pieces([5,126,1,126,2,126,3]) == [[1],[2]]",
                    "pieces([2,126,3]) == []",
                ],
            ),
            "recover": (
                """from stuff import stuff
from unstuff import unstuff
from pieces import pieces
def recover(stream):
    out=[]
    for block in pieces(stream):
        data=unstuff(block)
        if stuff(data)==block:
            out.append(data)
    return out
""",
                "out.append(data)",
                "out.extend(data)",
                [
                    "recover([126,126]) == [[]]",
                    "recover([126,125,94,126,3,126]) == [[126],[3]]",
                    "recover([126]) == []",
                ],
            ),
        },
        """from random import Random
from stuff import stuff
from unstuff import unstuff
from pieces import pieces
from recover import recover
rng=Random(519)
assert recover([])==[] and pieces([])==[]
for _ in range(250):
    frames=[rng.choices([125,126,93,94,0,255,rng.randrange(256)],k=rng.randrange(12)) for i in range(rng.randrange(9))]
    stream=[125,3,126]
    blocks=[]
    for f in frames:
        b=[a for n in f for a in {125:[125,93],126:[125,94]}.get(n,[n])]
        arg=f.copy()
        assert stuff(arg)==b and arg==f
        arg=b.copy()
        assert unstuff(arg)==f and arg==b
        blocks.append(b)
        stream+=b+[126]
    stream.extend([125,0])
    arg=stream.copy()
    assert pieces(arg)==blocks and arg==stream
    assert recover(arg)==frames and arg==stream
""",
    ),
    "forecast": case(
        "Repair weighted quantile forecasting metrics. All vectors are equal-length lists of integers. "
        "residuals.py residuals(actual,pred) returns a list of actual minus prediction elementwise. "
        "pinball.py pinball(errors,q) returns a list with max(q*e,(q-1)*e) for each error e, "
        "0<=q<=1. weighted.py weighted(values,weights) computes the weighted mean of float values "
        "with nonnegative integer weights, returning 0.0 if their sum is zero. "
        "evaluate.py evaluate(actual,pred,weights,qs) must use all three helpers to return a list of "
        "weighted mean losses for every quantile in the list qs, preserving order and duplicates. "
        "Do not mutate inputs. Preserve signatures and imports.",
        {
            "residuals": (
                """def residuals(actual,pred):
    return [x-y for x,y in zip(actual,pred)]
""",
                "x-y",
                "y-x",
                [
                    "residuals([2],[4]) == [-2]",
                    "residuals([4,0],[1,2]) == [3,-2]",
                    "residuals([],[]) == []",
                ],
            ),
            "pinball": (
                """def pinball(errors,q):
    return [max(q*e,(q-1)*e) for e in errors]
""",
                "max(",
                "min(",
                [
                    "pinball([4],0.25) == [1]",
                    "pinball([-2,0,4],0.5) == [1,0,2]",
                    "pinball([],1) == []",
                ],
            ),
            "weighted": (
                """def weighted(values,weights):
    denom=sum(weights)
    return sum(x*w for x,w in zip(values,weights))/denom if denom else 0.0
""",
                "denom=sum(weights)",
                "denom=len(weights)",
                [
                    "weighted([4],[2]) == 4",
                    "weighted([1,4],[1,3]) == 3.25",
                    "weighted([1,4],[0,0]) == 0",
                ],
            ),
            "evaluate": (
                """from residuals import residuals
from pinball import pinball
from weighted import weighted
def evaluate(actual,pred,weights,qs):
    errors=residuals(actual,pred)
    return [weighted(pinball(errors,q),weights) for q in qs]
""",
                "in qs]",
                "in sorted(set(qs))]",
                [
                    "evaluate([2],[1],[1],[1,0]) == [1,0]",
                    "evaluate([0,2],[1,1],[1,1],[0.5,0.5]) == [0.5,0.5]",
                    "evaluate([],[],[],[]) == []",
                ],
            ),
        },
        """from random import Random
from residuals import residuals
from pinball import pinball
from weighted import weighted
from evaluate import evaluate
rng=Random(903)
for _ in range(300):
    n=rng.randrange(16)
    a,p=[rng.choices(range(-12,13),k=n) for _ in range(2)]
    w=rng.choices(range(5),k=n)
    qs=rng.choices([0,.125,.25,.5,.75,1],k=rng.randrange(10))
    e=[a[i]-p[i] for i in range(n)]
    assert residuals(a.copy(),p.copy())==e
    expected=[]
    for q in qs:
        losses=[abs(z)*(q if z>0 else 1-q) for z in e]
        assert pinball(e.copy(),q)==losses
        expanded=[v for i,v in enumerate(losses) for _ in range(w[i])]
        expected.append(sum(expanded)/(len(expanded) or 1))
        assert abs(weighted(losses.copy(),w.copy())-expected[-1])<1e-10
    args=[x.copy() for x in (a,p,w,qs)]
    out=evaluate(*args)
    assert args==[a,p,w,qs] and type(out) is list and len(out)==len(qs)
    assert all(abs(x-y)<1e-10 for x,y in zip(out,expected))
""",
    ),
}


def spec():
    return {
        **manifest(),
        "transfer": base.fingerprint(Path(__file__).read_text()),
        "phase": "Transfer after development repeat. Hold the runtime and policy fixed.",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base.ROOT = HERE / "transfer"
    base.CASES = CASES
    base.manifest = spec
    asyncio.run(base.main(sys.argv[1:]))
