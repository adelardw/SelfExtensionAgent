EXTRA = {
    "merge": "assert unit([(4,4)])==[] and total(iter([(-7,-3),(-4,-2),(-9,-7)]))==7",
    "loss": "assert unit([])=={} and total(iter([(1,-2,3),(2,5,-4),(2,3,0)]))==5.5",
    "congruence": "assert unit([])==(0,1) and unit([(-1,6),(3,4)])==(11,12) and total(iter([(0,1)]))==1 and unit([(1,4),(7,8)]) is None",
    "holes": "assert unit([])==[(0,100)] and unit([(7,7),(3,3)])==[(0,100)] and total(iter([(0,100)]))==0",
    "events": "assert unit([(2,2)])==[] and total(iter([(-4,8),(0,10),(3,6),(6,7)]))==4 and unit([(0,2),(0,2)])==[(0,2),(2,0)]",
    "recall": "assert total(iter([(1,1,0)])) is None and unit([(1,2,4),(2,2,0)])=={1:0} and total([(3,3,8),(2,3,2),(2,2,3)])==.8",
    "ranking": "assert unit([])==[] and total([(0,0)]) is None and total(iter([(3,1),(0,0),(3,0),(1,1)]))==0.625 and total([(1,0),(1,1)])==.5",
    "linear": "assert unit([(0,0,7),(-2,4,6)])==[(0,1),(1,3)] and total([])==0 and total(iter([(1,2,4),(1,3,6)])) is None and total([(3,3,6),(1,0,3)])==3",
    "bounds": "n=10**30\nassert unit([])==(None,None) and unit([(0,0),(-3,-(3*n+1))])==(n+1,None) and total(iter([(1,-1),(-1,1)]))==1 and unit([(0,-3)]) is None and total([]) is None",
}
