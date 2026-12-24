from ..tasks import Family

FAMILIES = {
    "changes": Family(
        "unit(rows) takes one-shot pairs (integer time, integer value) in arbitrary order. Last input wins at duplicate times. Return sorted list of (time,value), removing consecutive repeated values after sorting. Always keep first.",
        ("one-pass", "last-write", "deduplicate"),
        (
            "unit(iter([(2,1),(3,2),(1,1),(3,1)]))==[(1,1)]",
            "unit(iter([(5,4),(1,2),(3,3),(2,2)]))==[(1,2),(3,3),(5,4)]",
            "unit(iter([]))==[]",
        ),
        {
            "last": ("Return final value or None.", "total(iter([(0,3),(1,1)]))==1"),
            "area": (
                "Integrate the piecewise constant signal over the interval from first retained time to last retained time, using the left value for each interval. Empty gives zero.",
                "total(iter([(0,3),(4,1),(7,0)]))==15",
            ),
            "fall": (
                "Return list of times when value strictly decreased from previous retained value.",
                "total(iter([(0,3),(3,1),(1,4),(7,0)]))==[3,7]",
            ),
            "jump": (
                "Return time of largest absolute change from previous retained value, tie earliest; None without change.",
                "total(iter([(2,5),(3,1),(4,5)]))==3",
            ),
        },
    ),
    "votes": Family(
        "unit(rows) takes one-shot (integer group, integer class, positive integer votes) triples. Sum votes by class per group. Return dict mapping group to tuple (winning class, winner's summed votes, total votes in group). Ties to smallest class.",
        ("one-pass", "weighted", "smallest-tie"),
        (
            "unit(iter([(0,1,1),(0,2,2),(0,1,1)]))=={0:(1,2,4)}",
            "unit(iter([(2,1,1),(3,0,4),(2,2,5)]))=={2:(2,5,6),3:(0,4,4)}",
            "unit(iter([]))=={}",
        ),
        {
            "size": ("Return number of groups.", "total([(1,0,2)])==1"),
            "majority": (
                "Return sorted list of group IDs with strict majority of votes for winner.",
                "total(iter([(1,1,1),(1,2,1),(3,4,2)]))==[3]",
            ),
            "weakest": (
                "Return group id with minimum winning fraction, ties to smallest group. None if empty.",
                "total(iter([(1,1,1),(1,2,1),(3,4,2)]))==1",
            ),
            "sum": (
                "Return total number of losing votes across groups.",
                "total(iter([(1,1,1),(1,2,1),(3,4,2)]))==1",
            ),
        },
    ),
    "residues": Family(
        "unit(rows) takes one-shot pairs (integer x, positive integer m). Return sorted unique pairs (m, r) where r is x modulo m centered in the half-open interval [-m/2, m/2). Use exact integer arithmetic for arbitrarily large integers.",
        ("centered", "lower-inclusive", "exact"),
        (
            "unit(iter([(2,4),(-2,4),(3,5),(2,5)]))==[(4,-2),(5,-2),(5,2)]",
            "unit(iter([(0,1),(-1,2),(5,7)]))==[(1,0),(2,-1),(7,-2)]",
            "unit(iter([]))==[]",
        ),
        {
            "count": ("Return the number of unique pairs.", "total([(2,4)])==1"),
            "balanced": (
                "Return sorted unique moduli whose associated centered remainders sum to zero.",
                "total(iter([(1,3),(2,3),(1,4)]))==[3]",
            ),
            "pos": (
                "Return number of distinct pairs with positive remainder.",
                "total(iter([(2,5),(2,4)]))==1",
            ),
            "weight": (
                "Return sum of products m*r across distinct pairs.",
                "total(iter([(2,4),(2,5)]))==2",
            ),
        },
    ),
}
INPUTS = {
    "changes": "sorted list of (integer time,integer value) with unique times, consecutive repeats already removed, possibly empty",
    "votes": "dict integer group -> (winning class, winning vote count, total group votes), all integers, positive totals",
    "residues": "sorted list of unique (modulus m, signed centered remainder r) integer tuples",
}
