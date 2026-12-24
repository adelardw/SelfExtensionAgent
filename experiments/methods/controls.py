"""Positive controls only for validating the independent grade, never solver inputs."""

CONTROL = {
    "interval": """def balanced_window(x):
    first={0:0}
    k=0
    best=(0,-1,-1)
    for j,v in enumerate(x,1):
        k+=(v>0)-(v<0)
        i=first.setdefault(k,j)
        if i<j: best=max(best,(j-i,i,j))
    return list(best[1:])
""",
    "rotation": """def ring_start(x):
    n=len(x)
    a=x+x
    i,j,k=0,1,0
    while max(i,j)<n and k<n:
        if a[i+k]==a[j+k]: k+=1; continue
        if a[i+k]>a[j+k]: i=max(i+k+1,j+1)
        else: j=max(j+k+1,i+1)
        k=0
    if k==n:
        p=abs(j-i)
        return i+(n-i-1)//p*p
    return min(i,j)
""",
    "horizon": """def higher_span(x):
    stack=[]
    out=[]
    n=len(x)
    for j,y in enumerate(x+x):
        while stack and x[stack[-1]%n]<=y: stack.pop()
        if j>=n: out.append(j-stack[-1]-1 if stack else n-1)
        stack.append(j)
    return out
""",
    "jackknife": """import numpy as np
from fractions import Fraction
def excluded_mean(x):
    vals=[Fraction(float(v)) for v in x]
    s=sum(vals)
    return np.array([float((s-v)/max(1,len(x)-1)) for v in vals])
""",
    "prox": """import numpy as np
def simplex_project(x):
    x=x-x.max()
    s=np.sort(x)[::-1]
    t=(s.cumsum()-1)/np.arange(1,len(x)+1)
    return np.maximum(0,x-t[s>t][-1])
""",
    "ranking": """import numpy as np
def past_rank(x):
    r=np.searchsorted(np.unique(x),x)+1
    v=[0]*(len(x)+1)
    out=[]
    def count(k):
        n=0
        while k: n+=v[k]; k-=k&-k
        return n
    for i,k in enumerate(r):
        out.append((count(k)+count(k-1))/(2*i) if i else .5)
        while k<len(v): v[k]+=1; k+=k&-k
    return np.array(out)
""",
    "reserve": "  omega",
    "mapping": "  simp [List.map_reverse, List.map_map]",
    "chain": """  induction xs with
  | nil => simp
  | cons a xs ih =>
    cases h : p a <;> simp [List.filter, h] <;> omega""",
}
