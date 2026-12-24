"""Fresh two-component Python contracts. Public examples in prompts, held-out tests separate."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    family: str
    task: str
    public: str


CASES = {
    "merge": Case(
        "swe",
        "unit(rows) takes one-shot (start,end) integer pairs with start <= end. Return sorted list of disjoint half-open intervals merging overlaps and touches, drop empty. total(rows) uses unit to return union length.",
        "assert unit(iter([(2,4),(1,2),(7,7)]))==[(1,4)] and total(iter([(3,7),(1,4)]))==6",
    ),
    "loss": Case(
        "ml",
        "unit(rows) takes one-shot (integer class, true target, prediction) triples. Return dict class -> mean absolute error. total(rows) uses unit to return unweighted mean of class MAEs, or None for no samples.",
        "assert unit(iter([(2,1,3),(2,0,4)]))=={2:3} and total(iter([(2,1,3),(2,0,4),(8,0,1)]))==2 and total([]) is None",
    ),
    "congruence": Case(
        "math",
        "unit(rows) takes one-shot (residue, positive modulus) integer pairs. Return (least nonnegative common solution, lcm of moduli) or None if inconsistent. Empty gives (0,1). No brute force. total(rows) uses unit to return smallest strictly positive solution or None.",
        "assert unit(iter([(3,4),(5,6)]))==(11,12) and total([(0,2),(0,3)])==6 and total([(1,2),(0,4)]) is None",
    ),
    "holes": Case(
        "swe",
        "unit(rows) takes one-shot (start,end) integer half-open intervals inside [0,100], start<=end. Return sorted list of maximal uncovered nonempty intervals inside [0,100] as tuples. total(rows) uses unit to return sum of squares of gap lengths.",
        "assert unit(iter([(4,8),(2,6),(10,100)]))==[(0,2),(8,10)] and total(iter([(5,98)]))==29",
    ),
    "events": Case(
        "swe",
        "unit(rows) takes one-shot (start,end) integer half-open intervals with start<=end. Return sorted list of (time,active_count) after simultaneous changes, omitting zero net changes and empty intervals. total(rows) uses unit to return length of time covered by exactly two intervals.",
        "assert unit(iter([(1,3),(3,7),(4,6)]))==[(1,1),(4,2),(6,1),(7,0)] and total([(1,3),(1,2)])==1",
    ),
    "recall": Case(
        "ml",
        "unit(rows) takes one-shot (true_class,predicted_class,nonnegative_integer_weight) triples. Return dict class -> weighted recall only for positive true support. total(rows) uses unit to return unweighted mean of these recalls or None when undefined.",
        "assert unit(iter([(0,0,1),(0,1,3),(1,0,0)]))=={0:0.25} and total([(1,2,1),(2,2,2)])==0.5 and total([]) is None",
    ),
    "ranking": Case(
        "ml",
        "unit(rows) takes one-shot (integer score,binary label) pairs. Return sorted ascending list of (score,positives,negatives) grouped by score. total(rows) uses unit to compute ROC AUC with half credit for ties in O(n log n), or None if a class is missing.",
        "assert unit(iter([(1,1),(1,0),(0,0)]))==[(0,0,1),(1,1,1)] and total([(1,1),(1,0),(0,0)])==.75 and total([]) is None",
    ),
    "linear": Case(
        "math",
        "unit(rows) takes one-shot (a,b,m) integer triples m>0 requiring a*x=b mod m. Return list of normalized (smallest nonnegative residue, positive reduced modulus) for each in input order or None if any individually impossible. total(rows) uses unit and returns least nonnegative simultaneous solution or None, empty gives 0. No brute force.",
        "assert unit(iter([(2,4,6),(2,0,2)]))==[(2,3),(0,1)] and total([(2,4,6),(1,3,4)])==11 and total([(0,1,2)]) is None",
    ),
    "bounds": Case(
        "math",
        "unit(rows) takes one-shot (a,b) integers imposing a*x<=b for integer x. Return tight inclusive (lower,upper), using None for unbounded sides. Return None if inconsistent. total(rows) uses unit to return number of integer solutions or None if infinite. Exact arbitrary precision.",
        "assert unit(iter([(-2,-3),(3,10)]))==(2,3) and total([(-2,-3),(3,10)])==2 and total([(0,-1)])==0",
    ),
}
