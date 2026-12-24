CASES = {
    "leaders": (
        "Return a list of the items strictly larger than the mean of ALL items. Preserve duplicates and order, empty gives [].",
        "unit(iter([3,5,8,4,8]),0)==[8,8]",
    ),
    "before": (
        "Return a list of indices i such that sum strictly before i exceeds sum strictly after i.",
        "unit(iter([3,1,2]),0)==[1,2]",
    ),
    "normalize": (
        "Return list of pairs (value-minimum,maximum-value) for all items, in order. Empty gives [].",
        "unit(iter([7,3,5]),0)==[(4,0),(0,4),(2,2)]",
    ),
    "distances": (
        "Return a list with abs(value - sum of all items) at each position.",
        "unit(iter([3,-2,7]),0)==[5,10,1]",
    ),
    "middle": (
        "Return a list containing only values strictly between the smallest and largest, with original zero-based indices as (index,value), in input order.",
        "unit(iter([4,1,5,3]),0)==[(0,4),(3,3)]",
    ),
    "scaled": (
        "Return list of each item multiplied by the number of items, in original order.",
        "unit(iter([1,-3,4]),0)==[3,-9,12]",
    ),
    "outside": (
        "Return sum of all values strictly less than the arithmetic mean of all values. Empty returns 0.",
        "unit(iter([1,1,4,8]),0)==2",
    ),
    "maxpos": (
        "Return list of all zero-based positions containing the largest value. Empty gives [].",
        "unit(iter([4,7,7,2]),0)==[1,2]",
    ),
    "delete": (
        "Return a list of totals obtained by deleting each single position from the original sequence. Keep position order.",
        "unit(iter([8,3,5]),0)==[8,13,11]",
    ),
    "nextmax": (
        "Return list of all numbers immediately following a maximum value of the whole sequence. Preserve order.",
        "unit(iter([5,2,5,5,1]),0)==[2,5,1]",
    ),
    "rise": (
        "Return count of adjacent pairs where second item is strictly larger than first.",
        "unit(iter([2,4,4,1,2]),0)==2",
    ),
    "running": (
        "Return list of running maximum values in order. Empty gives [].",
        "unit(iter([3,1,5,4]),0)==[3,3,5,5]",
    ),
}
