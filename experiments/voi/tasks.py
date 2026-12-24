"""Frozen synthetic repairs. Keep reference implementations and hidden tests off the prompt."""

_REBUILD = {
    "dependents": """def dependents(graph):
    out = {k: set() for k in graph}
    for child, parents in graph.items():
        for parent in parents:
            out[parent].add(child)
    return out
""",
    "reachset": """def reachset(starts, edges):
    seen = set(starts)
    stack = list(seen)
    while stack:
        node = stack.pop()
        for nxt in edges[node]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen
""",
    "batches": """def batches(graph):
    remaining = set(graph)
    result = []
    while remaining:
        ready = sorted(k for k in remaining if not graph[k] & remaining)
        if not ready:
            raise ValueError("cycle")
        result.append(ready)
        remaining.difference_update(ready)
    return result
""",
    "buildplan": """from dependents import dependents
from reachset import reachset
from batches import batches


def buildplan(graph, changed):
    affected = reachset(changed, dependents(graph))
    subset = {k: graph[k] & affected for k in affected}
    return batches(subset)
""",
}

_CALIBRATION = {
    "bucketize": """def bucketize(rows, bins):
    groups = {}
    for confidence, label, weight in rows:
        key = min(bins - 1, confidence * bins // 1000)
        groups.setdefault(key, []).append((confidence, label, weight))
    return groups
""",
    "calgap": """def calgap(rows):
    delta = total = 0
    for confidence, label, weight in rows:
        delta += (confidence - label * 1000) * weight
        total += weight
    return abs(delta) / (1000 * total) if total else 0.0
""",
    "binshare": """def binshare(groups):
    totals = {k: sum(row[2] for row in rows) for k, rows in groups.items()}
    total = sum(totals.values())
    return {k: v / total if total else 0.0 for k, v in totals.items()}
""",
    "calreport": """from bucketize import bucketize
from calgap import calgap
from binshare import binshare


def calreport(rows, bins):
    groups = bucketize(rows, bins)
    shares = binshare(groups)
    gaps = {k: calgap(v) for k, v in groups.items()}
    return (sum(shares[k] * gaps[k] for k in groups), max(gaps.values(), default=0.0))
""",
}

_FAULTS = {
    "rebuild": {
        "dependents": (
            ("out[parent].add(child)", "out[child].add(parent)"),
            (
                "for k in graph}",
                "for k in graph if graph[k] or any(k in s for s in graph.values())}",
            ),
        ),
        "reachset": (
            ("return seen", "return seen - set(starts)"),
            ("stack.append(nxt)", "pass"),
        ),
        "batches": (
            ("result.append(ready)", "result.append(ready[::-1])"),
            ("return result", "return result[::-1]"),
        ),
        "buildplan": (
            ("changed, dependents(graph)", "changed, graph"),
            ("return batches(subset)", "return batches(subset)[::-1]"),
        ),
    },
    "calibration": {
        "bucketize": (
            ("bins - 1", "bins"),
            (
                "groups.setdefault(key, []).append(",
                "groups.setdefault(key, []).insert(0, ",
            ),
        ),
        "calgap": (("abs(delta)", "delta"), ("total += weight", "total += 1")),
        "binshare": (
            ("sum(row[2] for row in rows)", "sum(row[2] ** 2 for row in rows)"),
            ("for k, v in totals.items()", "for k, v in totals.items() if v"),
        ),
        "calreport": (
            ("shares[k] * gaps[k]", "gaps[k]"),
            ("max(gaps.values()", "min(gaps.values()"),
        ),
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
    "rebuild": {
        "task": (
            "Repair incremental parallel builds. A graph is a DAG dict mapping every string node to its set of "
            "direct prerequisites (all nodes listed). Do not mutate inputs. dependents.py dependents(graph) "
            "returns its reverse adjacency dict of sets including every node. reachset.py reachset(starts,edges) "
            "returns all nodes reachable from a list of valid starts following the adjacency dict edges, "
            "including the starts themselves. batches.py batches(graph) returns a list of sorted lists, "
            "each containing ALL nodes ready after previous batches, earliest batch first. Dependencies "
            "outside a subgraph are already satisfied. buildplan.py buildplan(graph,changed) must use all three "
            "helpers to batch only the changed nodes (list) and their transitive dependents in the induced "
            "subgraph. Return [] for nothing to build. Preserve imports and signatures."
        ),
        "modules": {
            "dependents": [
                "from dependents import dependents\nassert dependents({'x':set()}) == {'x':set()}",
                "from dependents import dependents\nassert dependents({'x':set(),'y':{'x'}}) == {'x':{'y'},'y':set()}",
                "from dependents import dependents\nassert dependents({}) == {}",
            ],
            "reachset": [
                "from reachset import reachset\nassert reachset(['u'],{'u':set()}) == {'u'}",
                "from reachset import reachset\nassert 'c' in reachset(['a'],{'a':{'b'},'b':{'c'},'c':set()})",
                "from reachset import reachset\nassert reachset([],{'a':set()}) == set()",
            ],
            "batches": [
                "from batches import batches\nassert batches({'t':set(),'s':set()}) == [['s','t']]",
                "from batches import batches\nassert batches({'x':{'z'},'z':set()}) == [['z'],['x']]",
                "from batches import batches\nassert batches({}) == []",
            ],
            "buildplan": [
                "from buildplan import buildplan\nassert buildplan({'x':set(),'z':{'x'}},['z']) == [['z']]",
                "from buildplan import buildplan\nassert buildplan({'x':set(),'z':{'x'}},['z','x']) == [['x'],['z']]",
                "from buildplan import buildplan\nassert buildplan({'p':set()},[]) == []",
            ],
        },
        "oracle": _REBUILD,
        "seeds": _seeds("rebuild", _REBUILD),
        "hidden": """from random import Random
from copy import deepcopy
from dependents import dependents
from reachset import reachset
from batches import batches
from buildplan import buildplan

rng = Random(7743)
for t in range(260):
    order = rng.sample(list('abcdefghijklmn'),t%14)
    graph = {k:{p for p in order[:j] if rng.randrange(3)==0} for j,k in enumerate(order)}
    reverse = {p:{k for k in graph if p in graph[k]} for p in graph}
    starts = rng.choices(order, k=t%6) if order else []
    before = deepcopy((graph,reverse,starts))
    ancestors = {}
    for key in order:
        ancestors[key] = {key}.union(*(ancestors[p] for p in graph[key]))
    affected = {key for key, deps in ancestors.items() if deps.intersection(starts)}
    def levels(keep):
        depth = {}
        for key in order:
            if key in keep:
                depth[key] = 1+max((depth[p] for p in graph[key] if p in keep),default=-1)
        return [sorted(k for k in keep if depth[k]==d) for d in sorted(set(depth.values()))]
    all_batches, planned = levels(set(graph)),levels(affected)
    assert dependents(graph) == reverse
    assert reachset(starts,reverse) == affected
    assert batches(graph) == all_batches
    assert buildplan(graph,starts) == planned
    assert (graph,reverse,starts) == before
""",
    },
    "calibration": {
        "task": (
            "Repair weighted binary calibration. Rows are lists of integer tuples (confidence in 0..1000, "
            "label in {0,1}, nonnegative weight). Keep signatures. bucketize.py bucketize(rows,bins) "
            "returns a dict from zero-based bin IDs to nonempty row lists in input order. For positive bins, "
            "split [0,1000] into equal-width left-closed bins, assigning 1000 to the last. "
            "calgap.py calgap(rows) returns absolute difference of weighted mean confidence/1000 and "
            "weighted mean label, zero if no mass. binshare.py binshare(groups) maps every input bin to its "
            "fraction of total weight, all zero when total is zero. calreport.py calreport(rows,bins) uses "
            "all three helpers and returns (sum of gaps weighted by bin shares, maximum bin gap), both "
            "zero for empty input. Absolute tolerance 1e-10."
        ),
        "modules": {
            "bucketize": [
                "from bucketize import bucketize\nassert bucketize([(1000,1,1)],2)=={1:[(1000,1,1)]}",
                "from bucketize import bucketize\nassert bucketize([(5,0,1),(3,1,0)],2)[0] == [(5,0,1),(3,1,0)]",
                "from bucketize import bucketize\nassert bucketize([(500,1,2)],2)=={1:[(500,1,2)]}",
            ],
            "calgap": [
                "from calgap import calgap\nassert abs(calgap([(250,1,1)])-.75)<1e-10",
                "from calgap import calgap\nassert abs(calgap([(500,0,2)])-.5)<1e-10",
                "from calgap import calgap\nassert calgap([]) == 0",
            ],
            "binshare": [
                "from binshare import binshare\nassert binshare({0:[(1,1,2)],1:[(5,1,6)]}) == {0:.25,1:.75}",
                "from binshare import binshare\nassert binshare({3:[(1,1,0)]}) == {3:0}",
                "from binshare import binshare\nassert binshare({}) == {}",
            ],
            "calreport": [
                "from calreport import calreport\nassert abs(calreport([(0,1,1),(1000,1,1)],2)[0]-.5)<1e-10",
                "from calreport import calreport\nassert calreport([(0,1,1),(1000,1,1)],2)[1] == 1",
                "from calreport import calreport\nassert calreport([],3)==(0,0)",
            ],
        },
        "oracle": _CALIBRATION,
        "seeds": _seeds("calibration", _CALIBRATION),
        "hidden": """from random import Random
from fractions import Fraction
from bucketize import bucketize
from calgap import calgap
from binshare import binshare
from calreport import calreport

rng=Random(9722)
def close(a,b):
    return abs(a-float(b)) <= 1e-10
for t in range(230):
    bins = 1 + t%9
    rows = [(rng.choice([0,500,1000,rng.randrange(1001)]),rng.randrange(2),
             rng.randrange(6) if t%7 else 0) for i in range(t%21)]
    groups={}
    for i in range(bins):
        selected=[r for r in rows if i*1000 <= r[0]*bins and
                  (r[0]*bins < (i+1)*1000 or i==bins-1)]
        if selected:
            groups[i]=selected
    assert bucketize(list(rows),bins) == groups
    expanded = {i:[r for r in g for _ in range(r[2])] for i,g in groups.items()}
    total=sum(map(len,expanded.values()))
    shares=binshare({i:g[:] for i,g in groups.items()})
    assert set(shares)==set(groups)
    score=peak=0
    for i,g in expanded.items():
        share=Fraction(len(g),max(total,1))
        assert close(shares[i],share)
        gap=abs(sum(Fraction(r[0],1000)-r[1] for r in g)/max(len(g),1))
        assert close(calgap(groups[i][:]),gap)
        score+=share*gap
        peak=max(peak,gap)
    result=calreport(rows,bins)
    assert isinstance(result,tuple) and len(result)==2
    assert close(result[0],score) and close(result[1],peak)
""",
    },
}
