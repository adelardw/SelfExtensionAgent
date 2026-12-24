from ..tasks import CASES, Case


# Same named interface, including one incompatible variant per domain.
def task(parent, goal, example, test, change=""):
    contract = CASES[parent].task.split(". total(")[0] + "."
    return Case(
        parent,
        contract + change + " total(rows) must call unit exactly once and " + goal,
        (example, test),
    )


TASKS = {
    "longest": task(
        "merge",
        "return length of the longest merged interval or zero.",
        "assert unit(iter([(1,2),(2,5),(9,9)]))==[(1,5)]",
        "assert total(iter([(3,7),(1,4),(20,21)]))==6 and total([])==0",
    ),
    "starts": task(
        "merge",
        "return the tuple of left endpoints of merged intervals.",
        "assert unit(iter([(1,3),(2,4)]))==[(1,4)]",
        "assert total(iter([(10,11),(0,1),(1,2)]))==(0,10)",
    ),
    "split": task(
        "merge",
        "return count of output intervals.",
        "assert unit([(0,3),(3,4)])==[(0,3),(3,4)]",
        "assert total(iter([(1,2),(2,3),(4,7)]))==3",
        " CHANGE: merge strict overlaps only. Touching intervals MUST remain separate.",
    ),
    "worst": task(
        "loss",
        "return the class with highest error, ties to smallest class, None if empty.",
        "assert unit(iter([(0,1,2),(0,1,4)]))=={0:2}",
        "assert total(iter([(2,1,4),(1,0,3)]))==1 and total([]) is None",
    ),
    "above": task(
        "loss",
        "return sorted list of classes whose MAE strictly exceeds 2.",
        "assert unit(iter([(1,1,2),(1,1,4)]))=={1:2}",
        "assert total(iter([(4,0,3),(3,0,2),(1,0,4)]))==[1,4]",
    ),
    "squared": task(
        "loss",
        "return the sum of the class errors, zero for empty.",
        "assert unit(iter([(1,0,3),(1,0,1)]))=={1:5}",
        "assert total(iter([(1,0,2),(2,0,3)]))==13 and total([])==0",
        " CHANGE: replace mean absolute error by mean SQUARED error for each class.",
    ),
}
