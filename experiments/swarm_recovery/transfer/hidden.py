EXTRA = {
    "longest": "assert total(iter([]))==0 and total([(-7,-6),(-6,2),(4,10),(0,1)])==9",
    "starts": "assert total(iter([]))==() and total([(1,1),(-1,4),(2,5),(6,9)])==(-1,6)",
    "split": "assert total(iter([]))==0 and total([(0,2),(2,4),(1,3),(6,6),(4,8)])==2",
    "worst": "assert total(iter([])) is None and total([(3,0,-10),(3,5,5),(2,0,6)])==2",
    "above": "assert total(iter([]))==[] and total([(5,0,-4),(5,0,0),(2,-5,0)])==[2]",
    "squared": "assert total(iter([]))==0 and total([(8,1,3),(8,1,1),(0,0,-2)])==6",
}
