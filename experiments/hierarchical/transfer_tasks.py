"""Fresh four-module fixtures for transfer. Only task, seeds and public checks are visible."""

_SLOTS = {
    "clipbusy": """def clipbusy(rows, start, end):
    result = []
    for a, b in rows:
        a = max(a, start)
        b = min(b, end)
        if a < b:
            result.append((a, b))
    return result
""",
    "coalesce": """def coalesce(rows):
    out = []
    for a, b in sorted(rows):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out
""",
    "freegaps": """def freegaps(busy, start, end):
    gaps = []
    cursor = start
    for a, b in busy:
        if cursor < a:
            gaps.append((cursor, a))
        cursor = b
    if cursor < end:
        gaps.append((cursor, end))
    return gaps
""",
    "nextslot": """from clipbusy import clipbusy
from coalesce import coalesce
from freegaps import freegaps


def nextslot(rows, start, end, duration):
    blocked = coalesce(clipbusy(rows, start, end))
    for a, b in freegaps(blocked, start, end):
        if b - a >= duration:
            return (a, a + duration)
    return None
""",
}

_RANKING = {
    "hitmask": """def hitmask(predicted, relevant, k):
    mask = []
    seen = set()
    for pos, item in enumerate(predicted):
        if pos >= k:
            break
        mask.append(int(item in relevant and item not in seen))
        seen.add(item)
    return mask
""",
    "apvalue": """def apvalue(mask, total, k):
    limit = min(total, k)
    if not limit:
        return 0.0
    hits = 0
    accum = 0.0
    for rank, hit in enumerate(mask, 1):
        if hit:
            hits += 1
            accum += hits / rank
    return accum / limit
""",
    "firstgain": """def firstgain(mask):
    for rank, hit in enumerate(mask, 1):
        if hit:
            return 1.0 / rank
    return 0.0
""",
    "macroeval": """from hitmask import hitmask
from apvalue import apvalue
from firstgain import firstgain


def macroeval(queries, k):
    ap = rr = 0.0
    count = 0
    for predicted, relevant in queries:
        mask = hitmask(predicted, relevant, k)
        ap += apvalue(mask, len(relevant), k)
        rr += firstgain(mask)
        count += 1
    return (ap / count, rr / count) if count else (0.0, 0.0)
""",
}

_FAULTS = {
    "slots": {
        "clipbusy": (("max(a, start)", "min(a, start)"), ("if a < b:", "if a <= b:")),
        "coalesce": (("a <= out", "a < out"), ("max(out[-1][1], b)", "b")),
        "freegaps": (
            ("cursor = b", "cursor = b + 1"),
            ("cursor < end", "cursor <= end"),
        ),
        "nextslot": ((">= duration", "> duration"), ("(a, a + duration)", "(a, b)")),
    },
    "ranking": {
        "hitmask": (
            ("pos >= k", "pos > k"),
            ("and item not in seen", "or item in seen"),
        ),
        "apvalue": (("min(total, k)", "total"), ("hits / rank", "1 / rank")),
        "firstgain": (("1.0 / rank", "1.0 / (rank + 1)"), ("return 0.0", "return 1.0")),
        "macroeval": (("ap +=", "ap ="), ("rr / count", "rr")),
    },
}


def _seeds(slug, source):
    out = {}
    for stem, text in source.items():
        for before, after in _FAULTS[slug][stem]:
            assert text.count(before) == 1
            text = text.replace(before, after)
        out[stem] = text
    return out


CASES = {
    "slots": {
        "task": (
            "Repair meeting scheduling for integer half-open intervals [a,b). Inputs may be one-pass. "
            "In clipbusy.py clipbusy(rows,start,end) intersects unsorted busy tuples with [start,end), "
            "dropping empty intersections and preserving order. In coalesce.py coalesce(rows) sorts "
            "nonempty intervals and merges overlapping OR touching ones. In freegaps.py "
            "freegaps(busy,start,end) returns all nonempty free intervals in order given merged sorted "
            "busy intervals inside the window. All three return lists of tuples. In nextslot.py "
            "nextslot(rows,start,end,duration) must use all three helpers to return the earliest available "
            "tuple of exactly duration units, or None. Assume start <= end and positive duration. Keep APIs."
        ),
        "modules": {
            "clipbusy": [
                "from clipbusy import clipbusy\nassert clipbusy([(2,7)],0,5) == [(2,5)]",
                "from clipbusy import clipbusy\nassert clipbusy([(0,0)],0,2) == []",
                "from clipbusy import clipbusy\nassert clipbusy([],1,5) == []",
            ],
            "coalesce": [
                "from coalesce import coalesce\nassert coalesce([(3,6),(1,3)]) == [(1,6)]",
                "from coalesce import coalesce\nassert coalesce([(1,8),(2,4)]) == [(1,8)]",
                "from coalesce import coalesce\nassert coalesce([(6,9),(0,1)]) == [(0,1),(6,9)]",
            ],
            "freegaps": [
                "from freegaps import freegaps\nassert freegaps([(1,3)],0,6) == [(0,1),(3,6)]",
                "from freegaps import freegaps\nassert freegaps([],4,4) == []",
                "from freegaps import freegaps\nassert freegaps([],0,4) == [(0,4)]",
            ],
            "nextslot": [
                "from nextslot import nextslot\nassert nextslot([],1,5,4) == (1,5)",
                "from nextslot import nextslot\nassert nextslot([(0,2)],0,8,2) == (2,4)",
                "from nextslot import nextslot\nassert nextslot([(1,4)],0,5,2) is None",
            ],
        },
        "oracle": _SLOTS,
        "seeds": _seeds("slots", _SLOTS),
        "hidden": """from random import Random
from itertools import groupby
from clipbusy import clipbusy
from coalesce import coalesce
from freegaps import freegaps
from nextslot import nextslot

rng = Random(55673)
for n in range(250):
    lo = rng.randrange(-8, 3)
    hi = lo + rng.randrange(13)
    rows = [tuple(sorted(rng.sample(range(-11, 16), 2))) for _ in range(n % 8)]
    window = set(range(lo, hi))
    pieces = [window.intersection(range(a,b)) for a,b in rows]
    clipped = [(min(p), max(p)+1) for p in pieces if p]
    assert clipbusy(iter(rows), lo, hi) == clipped
    taken = set().union(*pieces)
    busy, gaps = [], []
    for occupied, group in groupby(range(lo,hi), key=taken.__contains__):
        ticks = list(group)
        (busy if occupied else gaps).append((ticks[0], ticks[-1]+1))
    assert coalesce(iter(clipped)) == busy
    assert freegaps(iter(busy),lo,hi) == gaps
    for width in range(1, hi-lo+3):
        slots = ((i,i+width) for i in range(lo,hi-width+1) if taken.isdisjoint(range(i,i+width)))
        assert nextslot(iter(rows),lo,hi,width) == next(slots,None)
""",
    },
    "ranking": {
        "task": (
            "Repair search quality metrics for integer document IDs and integer cutoff k>=0. "
            "hitmask.py hitmask(predicted,relevant,k) returns a list of 0/1 for up to the first k "
            "predictions. Score 1 only for the first occurrence of a relevant ID. Duplicates consume ranks. "
            "apvalue.py apvalue(mask,total,k) sums precision at every hit rank in an already truncated mask "
            "and divides by min(total,k), total being the relevant set size. Zero for zero denominator. "
            "firstgain.py firstgain(mask) returns reciprocal first hit rank (1-based), zero without hits. "
            "macroeval.py macroeval(queries,k) must use all three helpers and return a tuple of mean AP "
            "and mean reciprocal rank over ALL (predicted, relevant_set) pairs, (0,0) for no queries. "
            "Predictions, queries and masks may be iterators. Preserve imports and signatures."
        ),
        "modules": {
            "hitmask": [
                "from hitmask import hitmask\nassert hitmask([4,1],{1},1) == [0]",
                "from hitmask import hitmask\nassert hitmask([2,2],{2},3) == [1,0]",
                "from hitmask import hitmask\nassert hitmask([],{1},3) == []",
            ],
            "apvalue": [
                "from apvalue import apvalue\nassert apvalue([1],4,1) == 1",
                "from apvalue import apvalue\nassert apvalue([1,1],2,2) == 1",
                "from apvalue import apvalue\nassert apvalue([0],0,1) == 0",
            ],
            "firstgain": [
                "from firstgain import firstgain\nassert firstgain([0,1,1]) == 0.5",
                "from firstgain import firstgain\nassert firstgain([0,0,0]) == 0",
                "from firstgain import firstgain\nassert 0 <= firstgain([1]) <= 1",
            ],
            "macroeval": [
                "from macroeval import macroeval\nassert macroeval([([1],{1}),([],{1})],1)[0] == 0.5",
                "from macroeval import macroeval\nassert macroeval([([],{1}),([2],{2})],1)[1] == 0.5",
                "from macroeval import macroeval\nassert macroeval([],0) == (0,0)",
            ],
        },
        "oracle": _RANKING,
        "seeds": _seeds("ranking", _RANKING),
        "hidden": """from random import Random
from fractions import Fraction
from hitmask import hitmask
from apvalue import apvalue
from firstgain import firstgain
from macroeval import macroeval

rng = Random(88565)
for n in range(120):
    k = n % 10
    queries = []
    aps, rrs = [], []
    for i in range(n % 13):
        pred = [rng.randrange(7) for _ in range(rng.randrange(16))]
        rel = set(rng.sample(range(8),rng.randrange(9)))
        queries.append((iter(pred),rel))
        top = pred[:k]
        ranks = sorted(top.index(x)+1 for x in rel if x in top)
        mask = [int(j+1 in ranks) for j in range(len(top))]
        assert hitmask(iter(pred),rel,k) == mask
        ap = sum(Fraction(j+1,r) for j,r in enumerate(ranks)) / max(1,min(k,len(rel)))
        rr = Fraction(1,ranks[0]) if ranks else 0
        assert abs(apvalue(iter(mask),len(rel),k) - float(ap)) < 1e-12
        assert abs(firstgain(iter(mask)) - float(rr)) < 1e-12
        aps.append(ap)
        rrs.append(rr)
    actual = macroeval(iter(queries),k)
    assert isinstance(actual,tuple) and len(actual) == 2
    for value, scores in zip(actual,(aps,rrs)):
        assert abs(value - float(sum(scores)/max(len(scores),1))) < 1e-12
""",
    },
}
