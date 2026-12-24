from ..tasks import Family

FAMILIES = {
    "segments": Family(
        "unit(rows) takes a one-shot iterable of integer timestamps. Return a sorted list of disjoint (start,end) tuples, maximal runs of consecutive distinct timestamps, both endpoints INCLUSIVE. Ignore duplicates.",
        ("inclusive", "sorted", "one-pass"),
        (
            "unit(iter([5,2,1,1,4]))==[(1,2),(4,5)]",
            "unit(iter([]))==[] and unit(iter([0]))==[(0,0)]",
            "unit(iter([1,-2,0,-1]))==[(-2,1)]",
        ),
        {
            "runs": ("Return number of runs.", "total(iter([2,4,5]))==2"),
            "missing": (
                "Return number of missing integers strictly between first and last run, excluding all present timestamps. Return 0 if no timestamps.",
                "total(iter([1,3,4,8]))==4 and total([])==0",
            ),
            "long": (
                "Return earliest start among longest runs by length, None if empty.",
                "total(iter([1,4,5,7,8]))==4 and total([]) is None",
            ),
            "keep": (
                "Return list of run lengths strictly greater than 1 in chronological order.",
                "total(iter([0,2,3,4,8,9]))==[3,2]",
            ),
            "points": (
                "Return list of singleton timestamps.",
                "total(iter([9,0,1,3,7,8]))==[3]",
            ),
        },
    ),
    "bins": Family(
        "unit(rows) takes one-shot (integer group, integer score) pairs. Return a dict mapping each group to a tuple (sample count, sum of scores, sum of squared scores). Do not deduplicate.",
        ("one-pass", "counts", "moments"),
        (
            "unit(iter([(1,-3),(1,1),(2,0)]))=={1:(2,-2,10),2:(1,0,0)}",
            "unit(iter([(0,2),(0,2)]))=={0:(2,4,8)} and unit(iter([]))=={}",
        ),
        {
            "size": (
                "Return total number of samples.",
                "total(iter([(0,2),(0,2)]))==2",
            ),
            "mean": (
                "Return dict group -> group mean of scores.",
                "total(iter([(1,-2),(1,1),(3,2)]))=={1:-.5,3:2}",
            ),
            "variance": (
                "Return dict group -> exact population variance as float. Avoid cancellation for large integers, compute integer numerator first.",
                "total(iter([(1,3),(1,5),(2,-9)]))=={1:1,2:0}",
            ),
            "energy": (
                "Return group id with maximum mean squared score. Break ties by smallest group id. None if empty.",
                "total(iter([(2,1),(1,-1)]))==1 and total([]) is None",
            ),
            "pooled": (
                "Return mean squared score across all observations or None if empty.",
                "total(iter([(0,1),(0,2),(3,4)]))==7 and total([]) is None",
            ),
        },
    ),
    "poly": Family(
        "unit(rows) takes one-shot (nonnegative integer exponent, signed integer coefficient) pairs representing polynomial terms. Return list of (exponent,coefficient) after summing like powers and dropping zero coefficients. Sort by decreasing exponent.",
        ("sparse", "canonical", "signed"),
        (
            "unit(iter([(0,1),(4,2),(4,-2),(1,3)]))==[(1,3),(0,1)]",
            "unit(iter([]))==[] and unit(iter([(3,0),(2,-2),(2,-1)]))==[(2,-3)]",
        ),
        {
            "degree": (
                "Return degree of polynomial or -1 if zero.",
                "total(iter([(1,2),(3,0)]))==1 and total([])==-1",
            ),
            "diff": (
                "Return derivative in same canonical sparse list representation, drop constant.",
                "total(iter([(0,7),(2,3),(1,1)]))==[(1,6),(0,1)]",
            ),
            "minus": (
                "Return polynomial value at x=-1 as exact integer.",
                "total(iter([(2,1),(3,-5)]))==6",
            ),
            "shift": (
                "Return list with all exponents reduced by smallest exponent present, preserving order and coefficients. Empty gives [].",
                "total(iter([(4,3),(2,1)]))==[(2,3),(0,1)] and total([])==[]",
            ),
            "signs": (
                "Return number of sign changes in nonzero coefficients ordered by decreasing power.",
                "total(iter([(1,-1),(3,2),(0,3)]))==2 and total([])==0",
            ),
        },
    ),
}

# Data seen by the second stage, on the same contract as the raw public examples.
INPUTS = {
    "segments": "sorted list of maximal consecutive integer runs as (start,end), INCLUSIVE, disjoint, empty possible",
    "bins": "dict mapping each integer group id to (sample count,sum of scores,sum of squared scores), nonempty groups, empty dict possible",
    "poly": "list of (exponent,coefficient) sorted by descending power, unique nonnegative exponents, no zero coefficients, empty possible",
}
