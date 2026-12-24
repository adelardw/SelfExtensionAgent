TESTS = {
    "paths": (
        "unit(iter(['/..','/./r/./s/..','/x/.hidden','/x/..','/r/']))==['/','/r','/x/.hidden'] and unit(iter([]))==[]",
        {
            "under": "total(iter(['/app2','/app/z/..','/app/a/z','/app/A','/app/../bin']))==['/app/a/z','/app/A']",
            "parents": "total(iter(['/','/../','/x/y/z','/x/y/k','/b']))==['/','/x/y'] and total(iter(['/']))==[]",
            "basename": "total(iter(['/','/a/../b','/b/','/b/b','/c/B']))=={'b':2,'B':1}",
            "common": "total(iter(['/a/b','/a/bb']))=='/a' and total(['/abc'])=='/abc' and total(['/','/a'])=='/'",
        },
    ),
    "confusion": (
        "unit(iter([(3,2,5),(2,2,3),(3,3,5),(5,5,0)]))=={2:(3,5,0),3:(5,0,5)} and unit(iter([]))=={}",
        {
            "precision": "total(iter([(3,2,5),(2,2,3),(3,3,5),(7,8,0)]))==.6875 and total([(1,1,0)]) is None",
            "iou": "total(iter([(1,2,3),(2,2,2),(1,1,4)]))==2 and total([(8,8,0)]) is None",
            "fscore": "total(iter([(0,1,3),(0,0,1),(1,1,2)]))=={0:5/17,1:10/13} and total([])=={}",
            "micro": "total(iter([(1,1,0)])) is None and total(iter([(3,2,5),(2,2,3),(3,3,5)]))==8/13",
        },
    ),
    "rational": (
        "unit(iter([(2,-7),(-1,-3),(0,7),(-4,14),(-6,1)]))==[(-6,1),(-2,7),(0,1),(1,3)] and unit(iter([]))==[]",
        {
            "median": "total(iter([(1,2),(2,4),(3,5),(-1,1)]))==(1,2) and total([(0,7)])==(0,1)",
            "between": "total(iter([(2*10**25-1,5*10**25),(1,3),(-2,6),(2,6)]))==2 and total(iter([]))==0",
            "floors": "total(iter([(-10**30-1,10**30),(1,-7),(3,2)]))==[-2,-1,1] and total([])==[]",
            "span": "total(iter([(10**30+1,10**30),(1,1)]))==(1,10**30) and total([(1,-3)])==(0,1)",
        },
    ),
}
