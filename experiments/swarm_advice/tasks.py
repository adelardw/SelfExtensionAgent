"""Public requirements and acceptance examples, one fixed API per exercise."""

NUM = "exact-int"
STREAM = "one-shot"
CASES = {
    "pages": (
        NUM,
        "Return (number of pages required, items on final page) for a nonnegative item count a and positive capacity b. Both zero if empty.",
        "unit(17,8)==(3,1) and unit(0,7)==(0,0)",
    ),
    "power": (
        NUM,
        "Return smallest nonnegative exponent e with b**e >= a. a>=1, b>=2.",
        "unit(9,3)==2 and unit(10,3)==3",
    ),
    "radius": (
        NUM,
        "Return radius rounded UP to nearest integer for point with signed integer coordinates (a,b) and origin (0,0).",
        "unit(3,4)==5 and unit(4,4)==6",
    ),
    "triangle": (
        NUM,
        "Given budget a>=0, return maximum k>=0 such that b*k*(k+1)/2 <= a. Price b is a positive integer.",
        "unit(12,2)==3 and unit(11,2)==2",
    ),
    "discount": (
        NUM,
        "Given nonnegative price a in cents, apply discount b basis points (0..10000). Round FINAL price to nearest cent, ties down.",
        "unit(5,5000)==2 and unit(7,1000)==6",
    ),
    "grid": (
        NUM,
        "Return nearest multiple of positive integer b to signed integer a. Break ties toward positive infinity.",
        "unit(-5,2)==-4 and unit(7,5)==5",
    ),
    "harmonic": (
        NUM,
        "Return floor of harmonic mean of two positive integers a,b.",
        "unit(4,8)==5 and unit(4,4)==4",
    ),
    "scaled": (
        NUM,
        "Return 1 if a/b is closer to 1/3 than 2/5, 2 if closer to 2/5, 0 on tie. a signed, b positive.",
        "unit(11,30)==0 and unit(1,3)==1",
    ),
    "center": (
        STREAM,
        "Return list of values strictly above their arithmetic mean, original order. Empty gives []. b unused.",
        "unit(iter([1,4,2,5]),0)==[4,5]",
    ),
    "trim": (
        STREAM,
        "Return input list without any occurrences of the minimum or maximum. Preserve order. b unused.",
        "unit(iter([2,4,1,1,3,4]),0)==[2,3]",
    ),
    "rare": (
        STREAM,
        "Return list of values occurring exactly b times, each once, ordered by FIRST appearance. b positive.",
        "unit(iter([3,5,5,3,1]),2)==[3,5]",
    ),
    "suffix": (
        STREAM,
        "Return list where each position contains sum of following elements strictly after that position. b unused.",
        "unit(iter([2,-1,4]),0)==[3,4,0]",
    ),
    "rebalance": (
        STREAM,
        "Return earliest zero-based index where sum strictly to left equals sum strictly to right. Return -1 if absent. b unused.",
        "unit(iter([2,3,2]),0)==1",
    ),
    "top": (
        STREAM,
        "Return all occurrences of the b largest DISTINCT values in original order. b>=0.",
        "unit(iter([1,4,3,5,4]),2)==[4,5,4]",
    ),
    "wrap": (
        "text",
        "a is a string. Return a rotated left by b places, b is a signed integer. Empty stays empty.",
        "unit('abc',-1)=='cab'",
    ),
    "mask": (
        "text",
        "Given string a, replace each maximal consecutive run of ASCII digits by the string b.",
        "unit('a123b4','X')=='aXbX'",
    ),
    "merge": (
        "lists",
        "a,b are sorted integer lists. Merge into sorted list keeping maximum multiplicity of each element in either input.",
        "unit([1,1,3],[1,2])==[1,1,2,3]",
    ),
    "split": (
        "lists",
        "a is a list of integers, b an integer. Split at every b, preserving empty groups including at the edges.",
        "unit([0,2,0,0],0)==[[],[2],[],[]]",
    ),
}
