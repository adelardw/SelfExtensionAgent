CONTROL = {
    "span": """def closest_left(x):
 s=[];r=[]
 for i,v in enumerate(x):
  while s and x[s[-1]]>=v: s.pop()
  r.append(s[-1] if s else -1)
  s.append(i)
 return r""",
    "schedule": """from collections import deque
def peak_segment(x):
 last={}
 d=deque()
 left=0
 high=x[0]
 total=0
 for i,v in enumerate(x):
  left=max(left,last.get(v,0))
  last[v]=i+1
  while d and d[0][0]<left: d.popleft()
  while d and d[-1][1]>=total:d.pop()
  d.append((i,total))
  total+=v
  high=max(high,total-d[0][1])
 return high""",
    "count": """def subarray_divisible(x):
 s=r=0
 counts=[0]*len(x)
 counts[0]=1
 for v in x:
  s=(s+v)%len(x)
  r+=counts[s]
  counts[s]+=1
 return r""",
    "density": """import numpy as np
def log_probabilities(x):
 a=x-x.max()
 return a-np.log(np.exp(a).sum())""",
    "shrink": """import numpy as np
def isotonic_fit(x):
 d=[]
 for v in x:
  s,n=v,1
  while d and d[-1][0]*n>s*d[-1][1]:
   u,m=d.pop()
   s+=u
   n+=m
  d.append((s,n))
 return np.array([s/n for s,n in d for _ in range(n)])""",
    "entropy": """import numpy as np
def empirical_entropy(x):
 p=np.unique(x,return_counts=True)[1]/len(x)
 return -np.sum(p*np.log(p))""",
    "offset": "  exact ⟨m-n, by omega, by omega⟩",
    "distrib": "  exact and_or_left",
    "filter": "  simp [List.filter_append, List.filter_reverse]",
}
