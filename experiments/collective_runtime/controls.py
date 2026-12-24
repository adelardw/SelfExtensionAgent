"""Reference solutions used strictly during offline validation of the graders."""

CONTROL = {
    "peaks": """def record_gaps(x):
 n=len(x)
 r=[0]*n
 s=[]
 for j in range(2*n):
  while s and x[s[-1]]<x[j%n]:
   i=s.pop()
   r[i]=j-i
  if j<n:s.append(j)
 return r""",
    "prefix": """def fewest_tiles(x):
 s=set()
 n=1
 for v in x:
  if -v in s:
   s.clear()
   n+=1
  s.add(v)
 return n""",
    "projection": """import numpy as np
def clip_mass(x):
 z=x-x.max()
 u=np.sort(z)[::-1]
 t=(u.cumsum()-1)/np.arange(1,len(x)+1)
 return np.maximum(z-t[u>t][-1],0)""",
    "deviance": """import numpy as np
from fractions import Fraction
def loo_mean(x):
 q=[Fraction(float(v)) for v in x]
 s=sum(q)
 return np.array([float((s-v)/max(1,len(q)-1)) for v in q])""",
    "nested": "  exact ⟨c-(a+b), by omega, by omega⟩",
    "revmap": "  simp",
    "parity": "  by_cases h : n % 2 = 0\n  · exact Or.inl ⟨n/2, by omega⟩\n  · exact Or.inr ⟨n/2, by omega⟩",
    "step": """def step_cut(x):
 s={}
 j=0
 best=(0,0)
 for i,v in enumerate(x):
  s[v]=i
  while max(s)-min(s)>2:
   oldest=min(s,key=s.get)
   j=s.pop(oldest)+1
  best=max(best,(i-j+1,j))
 return best[1]""",
    "ranks": """import numpy as np
def fractional_cdf(x):
 s=np.sort(x)
 return (s.searchsorted(x)+s.searchsorted(x,side="right"))/(2*len(s))""",
}
