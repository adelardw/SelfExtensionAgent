"""Public contract families. One calibration task followed by four distinct consumers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    contract: str
    facts: tuple[str, ...]
    probes: tuple[str, ...]
    tasks: dict[str, tuple[str, str]]


FAMILIES = {
    "paths": Family(
        "unit(rows) consumes a one-shot iterable of absolute POSIX path strings. Return a list of canonical paths, preserving first appearance only after normalization. Ignore empty segments and '.', resolve '..' without going above root. No imports. Keep case.",
        ("absolute", "ordered-unique", "root-clamp"),
        (
            "unit(iter(['/a/./b/','/a//b','/']))==['/a/b','/']",
            "unit(iter(['/../../x','/y/../x','/./','/z/..']))==['/x','/']",
            "unit(iter(['/B','/a','/B','/b','/a/x/..']))==['/B','/a','/b']",
        ),
        {
            "depth": (
                "Return the maximum number of segments, zero if empty.",
                "total(iter(['/a','/a/b','/']))==2 and total([])==0",
            ),
            "under": (
                "Return all canonical paths strictly below /app, as a list in canonical input order.",
                "total(iter(['/app','/apple/z','/app/a','/app/./a']))==['/app/a']",
            ),
            "parents": (
                "Return sorted unique immediate parents of all nonroot canonical paths, as absolute strings in a list.",
                "total(iter(['/a','/a/z','/b/c','/']))==['/','/a','/b']",
            ),
            "basename": (
                "Return a dict of basename -> count over all nonroot canonical paths.",
                "total(iter(['/a/x','/x','/','/b']))=={'x':2,'b':1}",
            ),
            "common": (
                "Return longest shared ancestor including self, '/' if no shared segments or empty input.",
                "total(iter(['/aa/b','/aa/b/c']))=='/aa/b' and total([])=='/'",
            ),
        },
    ),
    "confusion": Family(
        "unit(rows) consumes one-shot (true_class,predicted_class,weight) triples of integers, weights nonnegative. Return dict class -> tuple (TP,FP,FN) of weighted counts, for every class appearing on either side of a positive-weight triple. Ignore zero-weight rows.",
        ("weighted", "predicted-union-true", "one-pass"),
        (
            "unit(iter([(1,2,3),(1,1,2)]))=={1:(2,0,3),2:(0,3,0)}",
            "unit(iter([(1,1,0),(2,3,5),(3,2,7)]))=={2:(0,7,5),3:(0,5,7)}",
            "unit(iter([(0,-1,2),(0,-1,1),(-1,-1,6)]))=={0:(0,0,3),-1:(6,3,0)}",
        ),
        {
            "tp": (
                "Return sum of all true positives.",
                "total(iter([(0,1,2),(1,1,3)]))==3",
            ),
            "precision": (
                "Return macro precision averaged only over classes with positive predicted support, None if undefined.",
                "total(iter([(1,2,1),(2,2,3)]))==.75 and total([]) is None",
            ),
            "iou": (
                "Return the smallest class ID among classes minimizing intersection-over-union TP/(TP+FP+FN), None if empty.",
                "total(iter([(3,2,1),(1,1,3)]))==2 and total([]) is None",
            ),
            "fscore": (
                "Return dict class -> F2, defined as 5TP/(5TP+4FN+FP).",
                "total(iter([(1,2,1),(1,1,1)]))=={1:5/9,2:0}",
            ),
            "micro": (
                "Return micro precision across all classes, None if undefined.",
                "total(iter([(0,1,2),(1,1,3)]))==.6 and total([]) is None",
            ),
        },
    ),
    "rational": Family(
        "unit(rows) consumes one-shot integer (p,q) pairs q nonzero representing fractions. Return sorted list of distinct pairs in strictly increasing numerical order, reduced, denominator positive. Arbitrarily large integers. Exact arithmetic. You may import fractions inside functions.",
        ("exact", "signed", "canonical", "sorted"),
        (
            "unit(iter([(2,-4),(0,-9),(1,2),(-1,2)]))==[(-1,2),(0,1),(1,2)]",
            "unit(iter([(10**25+1,10**25),(1,1),(3,-3)]))==[(-1,1),(1,1),(10**25+1,10**25)]",
            "unit(iter([(3,7),(1,3),(-1,-3),(2,9)]))==[(2,9),(1,3),(3,7)]",
        ),
        {
            "count": (
                "Return count of distinct fractions.",
                "total(iter([(1,2),(2,4)]))==1",
            ),
            "median": (
                "Return lower median as a reduced pair, None for empty.",
                "total(iter([(3,5),(1,4),(1,7),(2,1)]))==(1,4) and total([]) is None",
            ),
            "between": (
                "Return count of distinct fractions strictly between -1/3 and 2/5.",
                "total(iter([(-1,3),(0,1),(2,5),(1,4)]))==2",
            ),
            "floors": (
                "Return sorted list of distinct integer floors of the fractions.",
                "total(iter([(-1,2),(1,5),(3,7)]))==[-1,0]",
            ),
            "span": (
                "Return largest minus smallest as a reduced pair with positive denominator or None for empty.",
                "total(iter([(-1,3),(1,6)]))==(1,2) and total([]) is None",
            ),
        },
    ),
}
