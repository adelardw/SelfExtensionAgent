"""Grader controls only. None of these files are mounted in trial workspaces."""

CONTROL = {
    "multidiff": """from collections import defaultdict,deque
def unmatched(left,right):
 q=defaultdict(deque)
 for i,x in enumerate(left):q[x].append(i)
 b=[]
 for i,x in enumerate(right):
  if q[x]:q[x].popleft()
  else:b.append(i)
 return sorted(i for v in q.values() for i in v),b
""",
    "interval_union": """from collections import Counter
def segments(pairs,k):
 d=Counter()
 for a,b in pairs:d[a]+=1;d[b]-=1
 n=0;ans=[]
 for x in sorted(d):
  if n<k<=n+d[x]:start=x
  if n>=k>n+d[x]:ans.append((start,x))
  n+=d[x]
 return ans
""",
    "window": """from collections import deque
def peaks(xs,k):
 q=deque()
 for i,v in enumerate(xs):
  if q and q[0][0]<=i-k:q.popleft()
  while q and q[-1][1]<=v:q.pop()
  q.append((i,v))
  yield q[0][0]
""",
    "midrank": """import numpy as np
def percentiles(x):
 z=np.sort(x)
 return (np.searchsorted(z,x)+np.searchsorted(z,x,side="right"))/(2*len(x))
""",
    "weighted_rows": """import numpy as np
def stats(x,w):
 a=np.where(np.isfinite(x),w,0.)
 x=np.where(np.isfinite(x),x,0.)
 s=a.sum(axis=1)
 s=np.where(s,s,1.)
 u=(a*x).sum(axis=1)/s
 return np.column_stack((u, (a*(x-u[:,None])**2).sum(axis=1)/s))
""",
    "projection": """import numpy as np
def project(x):
 u=np.sort(x)[::-1]
 t=(u.cumsum()-1.)/np.arange(1,len(x)+1)
 return np.maximum(x-t[u>t][-1],0.)
""",
    "map_parts": "  rw [← List.map_append, List.take_append_drop]",
    "reverse_cat": "  simp",
    "double_filter": "  induction xs with\n  | nil => simp\n  | cons x xs ih => cases h : p x <;> simp [h, ih]",
}
