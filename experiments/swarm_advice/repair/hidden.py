# Trusted test oracle. Calls run only in the project sandbox.
REF = {
    "leaders": "[x for x in xs if x*len(xs)>sum(xs)]",
    "before": "[i for i in range(len(xs)) if sum(xs[:i])>sum(xs[i+1:])]",
    "normalize": "[(x-min(xs),max(xs)-x) for x in xs]",
    "distances": "[abs(x-sum(xs)) for x in xs]",
    "middle": "[(i,x) for i,x in enumerate(xs) if min(xs)<x<max(xs)]",
    "scaled": "[x*len(xs) for x in xs]",
    "outside": "sum(x for x in xs if x*len(xs)<sum(xs))",
    "maxpos": "[i for i,x in enumerate(xs) if x==max(xs)]",
    "delete": "[sum(xs)-x for x in xs]",
    "nextmax": "[y for x,y in zip(xs,xs[1:]) if x==max(xs)]",
    "rise": "sum(y>x for x,y in zip(xs,xs[1:]))",
    "running": "[max(xs[:i+1]) for i in range(len(xs))]",
}


def probe(name):
    return f"all(unit(iter(xs),0)==({REF[name]}) for xs in ([],[0],[3,3],[-1,-5,2,8,8,0],[4,-1,4],[1,2,3],list(range(64))))"
