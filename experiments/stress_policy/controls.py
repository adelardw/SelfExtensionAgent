"""Known-good controls for the offline graders only."""

CONTROL = {
    "draw": """def best_drawdown(x):
 best=0
 result=[-1,-1]
 key=(0,0,0)
 for j,y in enumerate(x):
  if y>=x[best]:best=j
  k=(x[best]-y,best-j,-best)
  if k>key:
   key=k
   result=[best,j]
 return result""",
    "ramp": """def maximum_ramp(x):
 s=[]
 for i,a in enumerate(x):
  if not s or x[s[-1]]>a:s.append(i)
 best=0
 for i in reversed(range(len(x))):
  while s and x[s[-1]]<=x[i]:best=max(best,i-s.pop())
 return best""",
    "quotas": """def near_repeats(x):
 def upto(k):
  counts={}
  i=ans=0
  for j,t in enumerate(x):
   counts[t]=counts.get(t,0)+1
   while len(counts)>k:
    y=x[i]
    counts[y]-=1
    if not counts[y]:del counts[y]
    i+=1
   ans+=j+1-i
  return ans
 return upto(2)-upto(1)""",
    "join": """from itertools import groupby
def pack(stream):
 for v,g in groupby(stream):
  yield v,sum(1 for _ in g)
def intersect(left,right):
 a,b=pack(left),pack(right)
 i,j=next(a,None),next(b,None)
 while i and j:
  u,v=i[0],j[0]
  if u==v:
   for _ in range(min(i[1],j[1])):yield u
  if u<=v:i=next(a,None)
  if v<=u:j=next(b,None)""",
    "margin": """import numpy as np
def margin_cost(x):
 return np.maximum(0,-x)+np.log1p(np.exp(-np.abs(x)))""",
    "directions": """import numpy as np
def unit_direction(x):
 y=x/(np.max(np.abs(x)) or 1)
 return y/(np.linalg.norm(y) or 1)""",
    "monotone": """import numpy as np
def fit_isotonic(x):
 stack=[]
 for a in x:
  s,n=a,1
  while stack and stack[-1][0]*n>s*stack[-1][1]:
   b,k=stack.pop()
   s+=b
   n+=k
  stack.append((s,n))
 return np.array([s/n for s,n in stack for _ in range(n)])""",
    "abstain": """import numpy as np
def curve(correct,confidence):
 out=[]
 bad=0
 order=np.argsort(confidence)[::-1]
 for i,j in enumerate(order,1):
  bad+=int(not correct[j])
  if i==len(order) or confidence[j]!=confidence[order[i]]:
   out.append((i/len(order),bad/i))
 return out
def area(correct,confidence):
 p=val=0.
 for q,r in curve(correct,confidence):
  val+=(q-p)*r
  p=q
 return val""",
    "countdown": """  induction n with
  | zero => simp
  | succ n ih =>
    have hp : 0 < 2 ^ n := Nat.pow_pos (by decide)
    rw [Nat.pow_succ]
    omega""",
    "lists": "  rw [List.map_reverse, List.sum_reverse]",
    "ceiling": "  omega",
    "filtering": """  induction xs with
  | nil => simp
  | cons a xs ih =>
    cases h : p a <;> simp [h] <;> omega""",
}
