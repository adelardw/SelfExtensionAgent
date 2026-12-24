"""Known controls for the offline grader. Never imported during inference."""

CONTROL = {
    "append": "  simp [List.count_append, Nat.add_comm]",
    "suffix": """  constructor
  · have eq : i + (j-i) = j := by omega
    simpa [List.drop_drop, eq] using List.take_append_drop (j-i) (xs.drop i)
  · simp""",
    "distance": """def closest_repeat(x):
 last={}
 i=j=-1
 for b,v in enumerate(x):
  if v in last and (i==-1 or b-last[v]<=j-i): i,j=last[v],b
  last[v]=b
 return [i,j]
""",
    "intervals": """def distinct_subtotals(x):
 seen={}
 pref=[0]
 count=[0,0]
 start=out=0
 for i,v in enumerate(x):
  count[pref[i]]+=1
  while start<=seen.get(v,-1):
   count[pref[start]]-=1
   start+=1
  seen[v]=i
  pref.append((pref[-1]+v)%2)
  out+=count[pref[-1]]
 return out
""",
    "percentiles": """import numpy as np
def excluded_percentiles(x):
 if len(x)==1:return np.array([.5])
 u=np.sort(x)
 return (u.searchsorted(x)+u.searchsorted(x,side='right')-1)/(2*(len(u)-1))
""",
    "energy": """import math,numpy as np
def running_rms(x):
 result=[]
 scale=0.
 ss=0.
 for i,v in enumerate(x,1):
  if abs(v)>scale:
   ss=ss*(scale/v)**2
   scale=abs(v)
  ss+=(v/scale)**2 if scale else 0
  result.append(scale*math.sqrt(ss/i))
 return np.array(result)
""",
}
