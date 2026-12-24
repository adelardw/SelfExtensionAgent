"""Oracles solely for testing the grader before freezing the study."""

CONTROL = {
    "runs": """from itertools import chain, groupby
def runs(xs):
 p=0
 for v,g in groupby(xs):
  stop=p+sum(1 for _ in g)
  yield v,p,stop
  p=stop
def stitch(chunks):return runs(chain.from_iterable(chunks))
""",
    "closure": """import heapq
def order(nodes,edges,targets):
 keys=list(nodes)
 pos={k:i for i,k in enumerate(keys)}
 deps={k:set() for k in keys}
 out={k:set() for k in keys}
 for a,b in edges:deps[b].add(a);out[a].add(b)
 pending=list(targets);seen=set()
 while pending:
  k=pending.pop()
  if k not in seen:seen.add(k);pending.extend(deps[k])
 q=[pos[k] for k in seen if not deps[k]]
 heapq.heapify(q);result=[]
 while q:
  k=keys[heapq.heappop(q)]
  result.append(k)
  for t in out[k]&seen:
   deps[t].remove(k)
   if not deps[t]:heapq.heappush(q,pos[t])
 if len(result)!=len(seen):raise ValueError
 return result
""",
    "join": """from bisect import bisect_right
def indexer(left,right,tolerance=None):
 groups={}
 for i,(k,t) in enumerate(right):groups.setdefault(k,[]).append((t,i))
 for g in groups.values():g.sort()
 out=[]
 for k,t in left:
  g=groups.get(k,[])
  j=bisect_right(g,(t,float('inf')))-1
  out.append(g[j][1] if j>=0 and (tolerance is None or t-g[j][0]<=tolerance) else -1)
 return out
""",
    "ranking": """def concordance(y,score,w):
 groups={}
 for t,c,x in zip(score,y,w):groups.setdefault(t,[0.,0.])[c]+=x
 a=b=s=0.
 for t in sorted(groups):
  i,j=groups[t];s+=(a+i/2)*j;a+=i;b+=j
 if not a*b:raise ValueError
 return s/(a*b)
""",
    "smoothing": """import numpy as np
def encode(keys,y,alpha):
 n=len(keys)
 if n<2:return np.full(n,np.nan)
 sums={};counts={}
 for k,v in zip(keys,y):sums[k]=sums.get(k,0.)+v;counts[k]=counts.get(k,0)+1
 g=(sum(y)-y)/(n-1)
 return np.array([(sums[k]-v+alpha*z)/(counts[k]-1+alpha) if counts[k]>1 else z for k,v,z in zip(keys,y,g)])
""",
    "softmax": """import numpy as np
def probabilities(x,mask):
 out=np.zeros_like(x,dtype=float)
 for i,(a,k) in enumerate(zip(x,np.broadcast_to(mask,x.shape))):
  pos=np.isposinf(a)&k;finite=np.isfinite(a)&k
  if pos.any():out[i,pos]=1/pos.sum()
  elif finite.any():
   z=np.exp(a[finite]-a[finite].max()); out[i,finite]=z/z.sum()
 return out
""",
    "reverse_partition": "  rw [← List.reverse_append, List.take_append_drop]",
    "selection": "  induction xs with\n  | nil => simp\n  | cons a xs ih => cases h : p a <;> simp [h] <;> omega",
    "tails": "  rw [List.drop_append, List.drop_eq_nil_of_le h, List.nil_append]",
}
